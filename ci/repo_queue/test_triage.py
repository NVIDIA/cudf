# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the issue event entry point without sending Slack messages."""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from subprocess import TimeoutExpired
from unittest.mock import Mock, call, patch
from urllib.parse import parse_qs, urlsplit

from triage import (
    apply_triage_duty,
    classify,
    dm_payload,
    main,
    propose,
    review_report,
    send_previews,
)
from triage_activity import RoutingEvidence, log_quota, topic_terms

REPOSITORY = "NVIDIA/cudf"


class IssueEventTests(unittest.TestCase):
    def run_event(
        self,
        repository,
        issue,
        *,
        roster_error=None,
        linked_responses=(),
        members=None,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            event = Path(tmp) / "event.json"
            event.write_text(
                json.dumps(
                    {
                        "action": "opened",
                        "repository": {"full_name": repository},
                        "issue": {"number": 42, "body": "<!channel>"},
                    }
                )
            )
            with ExitStack() as stack:
                stack.enter_context(
                    patch("sys.argv", ["triage.py", "--event", str(event)])
                )
                github = stack.enter_context(patch("triage.GitHub"))
                stack.enter_context(
                    patch("triage.slack_token", return_value="test-token")
                )
                post = stack.enter_context(patch("triage.post"))
                get = github.return_value.get
                get.side_effect = [
                    issue,
                    roster_error
                    or members
                    or [
                        {"login": "maintainer", "type": "User"},
                        {"login": "reporter", "type": "User"},
                    ],
                    *linked_responses,
                ]
                main()
                return get, post

    def test_event_sends_primary_and_observer_previews_as_plain_text(self):
        get, post = self.run_event(
            REPOSITORY,
            {
                "number": 42,
                "html_url": f"https://github.com/{REPOSITORY}/issues/42",
                "state": "open",
                "user": {"login": "reporter"},
                "title": "<!here>",
                "body": "import cudf",
                "labels": [],
            },
        )
        self.assertEqual(
            get.call_args_list,
            [
                call(f"repos/{REPOSITORY}/issues/42", timeout=30),
                call(
                    "orgs/NVIDIA/teams/cudf-python-codeowners/members?per_page=100",
                    paginate=True,
                    timeout=30,
                ),
            ],
        )
        self.assertEqual(post.call_count, 2)
        token, message = post.call_args_list[0].args
        post.assert_called_with(token, {**message, "channel": "U03GMCC3VNF"})
        self.assertEqual(token, "test-token")
        self.assertEqual(message["channel"], "U01PXPJ5741")
        self.assertFalse(message["mrkdwn"])
        self.assertFalse(message["link_names"])
        self.assertIn("Proposed label: Python", message["text"])
        self.assertIn("Suggested first contact: maintainer", message["text"])
        self.assertNotIn("<!", message["text"])

    def test_roster_timeout_still_sends_component_preview(self):
        _, post = self.run_event(
            REPOSITORY,
            {
                "number": 42,
                "state": "open",
                "user": {"login": "reporter"},
                "title": "import cudf fails",
                "labels": [],
            },
            roster_error=TimeoutExpired("gh", 30),
        )
        self.assertEqual(post.call_count, 2)
        _, message = post.call_args_list[0].args
        self.assertEqual(message["channel"], "U01PXPJ5741")
        self.assertIn("Proposed label: Python", message["text"])
        self.assertIn("Suggested first contact: None", message["text"])
        self.assertIn("Routing decision: vyasr to confirm", message["text"])
        self.assertIn(
            "Unable to read the codeowner team roster", message["text"]
        )

    def test_labeled_and_assigned_issue_skips_dm_and_roster_lookup(self):
        get, post = self.run_event(
            REPOSITORY,
            {
                "number": 42,
                "state": "open",
                "labels": [{"name": "Python"}],
                "assignees": [{"login": "maintainer"}],
            },
        )
        get.assert_called_once()
        post.assert_not_called()

    def test_linked_pr_reviewer_beats_rotation_and_excludes_reporter(self):
        _, post = self.run_event(
            REPOSITORY,
            {
                "number": 42,
                "html_url": f"https://github.com/{REPOSITORY}/issues/42",
                "state": "open",
                "user": {"login": "reporter"},
                "title": "import cudf fails",
                "body": f"Follow-up to https://github.com/{REPOSITORY}/pull/123",
                "labels": [],
            },
            linked_responses=(
                {"user": {"login": "reporter"}},
                [{"state": "APPROVED", "user": {"login": "maintainer"}}],
            ),
        )
        self.assertEqual(post.call_count, 2)
        _, message = post.call_args_list[0].args
        self.assertIn("Suggested first contact: maintainer", message["text"])
        self.assertIn("Eligible reviewer on linked PR #123", message["text"])

    def test_cited_review_comment_takes_precedence_only_on_the_linked_pr(self):
        for comment_pr, expected in [(123, "commenter"), (456, "maintainer")]:
            with self.subTest(comment_pr=comment_pr):
                _, post = self.run_event(
                    REPOSITORY,
                    {
                        "number": 42,
                        "html_url": f"https://github.com/{REPOSITORY}/issues/42",
                        "state": "open",
                        "user": {"login": "reporter"},
                        "title": "import cudf fails",
                        "body": (
                            f"Follow-up to https://github.com/{REPOSITORY}/pull/123 "
                            f"and https://github.com/{REPOSITORY}/pull/123/files#discussion_r99"
                        ),
                        "labels": [],
                    },
                    members=[
                        {"login": login, "type": "User"}
                        for login in ("commenter", "maintainer")
                    ],
                    linked_responses=(
                        {
                            "pull_request_url": f"https://api.github.com/repos/{REPOSITORY}/pulls/{comment_pr}",
                            "user": {"login": "commenter"},
                        },
                        {"user": {"login": "maintainer"}},
                        [],
                    ),
                )
                self.assertEqual(post.call_count, 2)
                _, message = post.call_args_list[0].args
                self.assertEqual(message["channel"], "U01PXPJ5741")
                self.assertIn(
                    f"Suggested first contact: {expected}", message["text"]
                )
                self.assertEqual(
                    "#discussion_r99" in message["text"], comment_pr == 123
                )

    def test_issue_closed_before_fetch_does_not_send(self):
        _, post = self.run_event(REPOSITORY, {"state": "closed"})
        post.assert_not_called()

    def test_observer_rejection_does_not_prevent_other_private_copies(self):
        config = {
            "repository": REPOSITORY,
            "primary_contact": "primary",
            "issue_triage": {
                "observers": ["PRIMARY", "observer", "alias", "other"]
            },
            "slack": {
                "users": {
                    "primary": "U123",
                    "observer": "U456",
                    "alias": "U456",
                    "other": "U789",
                },
            },
        }
        proposal = {
            "issue": 42,
            "component": "libcudf",
            "suggested_label": "libcudf",
            "first_contact": "codeowner",
            "reason": "Eligible codeowner selected by rotation",
        }
        with patch(
            "triage.post",
            side_effect=[None, RuntimeError("Slack error"), None],
        ) as post:
            with self.assertRaisesRegex(
                RuntimeError, "observer previews failed"
            ):
                send_previews(config, proposal, "test-token")
        self.assertEqual(
            [item.args[1]["channel"] for item in post.call_args_list],
            ["U123", "U456", "U789"],
        )


class ComponentEvidenceTests(unittest.TestCase):
    def test_generic_python_label_does_not_compete_with_one_specialty(self):
        for specialty in ("cudf.pandas", "cudf-polars", "pylibcudf"):
            with self.subTest(specialty=specialty):
                labels = sorted(["Python", specialty])
                components, evidence = classify(
                    {"labels": [{"name": label} for label in labels]},
                    {"Python": "python", specialty: "specialty"},
                )
                self.assertEqual(components, [specialty])
                self.assertEqual(evidence["existing_labels"], labels)

    def test_cross_component_labels_remain_ambiguous(self):
        for other in ("cudf-polars", "libcudf"):
            with self.subTest(other=other):
                labels = sorted(["Python", "cudf.pandas", other])
                components, evidence = classify(
                    {"labels": [{"name": label} for label in labels]},
                    {label: "team" for label in labels},
                )
                self.assertEqual(components, labels)
                self.assertEqual(evidence["existing_labels"], labels)

    def test_java_api_title_beats_native_implementation_reference(self):
        components, evidence = classify(
            {
                "labels": [],
                "title": "Java API for multi-column transform",
                "body": "The underlying implementation uses cudf::transform.",
            },
            {"Java": "java", "libcudf": "cpp"},
        )
        self.assertEqual(components, ["Java"])
        self.assertEqual(evidence["signal_source"], "title")

    def test_build_problem_beats_signals_in_reproduction_details(self):
        components, evidence = classify(
            {
                "labels": [],
                "title": "Build fails on aarch64",
                "body": (
                    "## Describe the bug\nBuilding libcudf fails when linking.\n"
                    "## Steps/Code to reproduce bug\n"
                    "```text\nUpdate cudf-polars test run list\nCMakeLists.txt\n```"
                ),
            },
            {"cudf-polars": "polars", "libcudf": "cpp", "CMake": "cmake"},
        )
        self.assertEqual(components, ["libcudf"])
        self.assertEqual(
            evidence["signal_source"], "problem or requested behavior"
        )

    def test_caller_generated_filter_column_points_to_polars(self):
        owners = {"libcudf": "cpp", "cudf-polars": "polars"}
        issue = {
            "labels": [],
            "title": "cudf-polars passes a filter to the libcudf Parquet reader",
            "body": (
                "## Describe the bug\n"
                "cudf-polars then passes the whole predicate to the libcudf "
                "reader. The file path column is generated by cudf-polars "
                "after the read."
            ),
        }
        self.assertEqual(classify(issue, owners)[0], ["cudf-polars"])
        for wording in (
            "is not generated",
            "is never generated",
            "isn't generated",
        ):
            with self.subTest(wording=wording):
                negated = {
                    **issue,
                    "body": issue["body"].replace("is generated", wording),
                }
                self.assertEqual(
                    classify(negated, owners)[0], ["cudf-polars", "libcudf"]
                )
        issue["body"] = "The libcudf reader raises an exception."
        self.assertEqual(
            classify(issue, owners)[0], ["cudf-polars", "libcudf"]
        )

    def test_native_narrowing_beats_polars_title_when_output_is_forwarded(
        self,
    ):
        owners = {"libcudf": "cpp", "cudf-polars": "polars"}
        issue = {
            "labels": [],
            "title": "cudf-polars returns a wrapped year",
            "body": (
                "## Describe the bug\n"
                "The function returns each component as `INT16` "
                "(cpp/src/datetime/datetime_ops.cu), and cudf-polars returns "
                "that column as is. A year beyond the range wraps."
            ),
        }
        self.assertEqual(classify(issue, owners)[0], ["libcudf"])
        for wording in ("never wraps", "does not wrap", "doesn't overflow"):
            with self.subTest(wording=wording):
                negated = {
                    **issue,
                    "body": issue["body"].replace("wraps", wording),
                }
                self.assertEqual(classify(negated, owners)[0], ["cudf-polars"])
        issue["labels"] = [{"name": "cudf-polars"}]
        self.assertEqual(classify(issue, owners)[0], ["cudf-polars"])

    def test_native_failure_beats_mentions_of_python_error_mapping(self):
        owners = {
            "libcudf": "cpp",
            "cudf-polars": "polars",
            "pylibcudf": "plc",
        }
        issue = {
            "labels": [],
            "title": "Regex compiler fails during expansion",
            "body": (
                "`cudf::strings::regex_program::create` can exhaust host memory. "
                "The failure occurs in cpp/src/strings/regex/regcomp.cpp. "
                "std::bad_alloc maps to MemoryError in Python for pylibcudf "
                "and cudf-polars callers."
            ),
        }
        self.assertEqual(classify(issue, owners)[0], ["libcudf"])
        issue["body"] = issue["body"].replace(
            "maps to MemoryError in Python", "is handled"
        )
        self.assertEqual(
            classify(issue, owners)[0], ["cudf-polars", "libcudf", "pylibcudf"]
        )

    def test_standalone_libcudf_reproduction_disambiguates_binding_report(
        self,
    ):
        owners = {"libcudf": "cpp", "pylibcudf": "python"}
        issue = {
            "labels": [],
            "title": "Parquet reader silently returns incorrect strings",
            "body": (
                "## Describe the bug\n"
                "With either codec, pylibcudf returns empty strings. "
                "This reproduces in libcudf independently of Spark."
            ),
        }
        components, evidence = classify(issue, owners)
        self.assertEqual(components, ["libcudf"])
        self.assertEqual(
            evidence["signal_source"], "standalone libcudf reproduction"
        )
        self.assertEqual(
            classify({**issue, "title": "pylibcudf API issue"}, owners)[0],
            ["pylibcudf"],
        )
        ambiguous = {
            **issue,
            "body": "pylibcudf calls libcudf. This never reproduces in libcudf without the wrapper.",
        }
        self.assertEqual(
            classify(ambiguous, owners)[0], ["libcudf", "pylibcudf"]
        )

    def test_problem_heading_supplies_component_evidence(self):
        components, evidence = classify(
            {
                "labels": [],
                "title": "Unexpected result",
                "body": (
                    "## Describe the bug in libcudf\nUnexpected output.\n"
                    "## Steps to reproduce\nimport cudf"
                ),
            },
            {"libcudf": "cpp", "Python": "python"},
        )
        self.assertEqual(components, ["libcudf"])
        self.assertEqual(
            evidence["signal_source"], "problem or requested behavior"
        )

    def test_environment_subsections_are_ignored_until_sibling_heading(self):
        issue = {
            "labels": [],
            "title": "Unexpected result",
            "body": "## Environment details\n### Python packages\nimport cudf",
        }
        owners = {"Java": "java", "Python": "python"}
        self.assertEqual(classify(issue, owners)[0], [])
        issue["body"] += "\n## Additional context\nai.rapids.cudf"
        self.assertEqual(classify(issue, owners)[0], ["Java"])


class RoutingEvidenceTests(unittest.TestCase):
    def test_reference_library_is_not_a_topic(self):
        self.assertEqual(
            topic_terms(
                "Incorrect output from read_parquet", "PyArrow reads it."
            ),
            ["read_parquet"],
        )

    def test_recent_expertise_requires_matching_work_before_the_issue(self):
        search = Mock()
        search.get.side_effect = [
            {
                "items": [
                    {
                        "number": 1,
                        "title": "Fix ColumnView",
                        "updated_at": "2026-11-10",
                    },
                    {
                        "number": 2,
                        "title": "Fix ColumnView.getData",
                        "updated_at": "2026-11-12",
                    },
                ]
            },
            {"items": []},
        ]
        github = Mock()
        github.get.side_effect = [
            {"merged_at": "2026-11-12T12:00:00Z"},
            {
                "merged_at": "2026-11-10T12:00:00Z",
                "user": {"login": "outsider"},
            },
            [{"filename": "java/src/ColumnView.java"}],
            [
                {
                    "state": "APPROVED",
                    "user": {"login": "expert"},
                    "submitted_at": "2026-11-09T12:00:00Z",
                },
                {
                    "state": "COMMENTED",
                    "user": {"login": "other"},
                    "submitted_at": "2026-11-09T12:00:00Z",
                },
            ],
        ]
        match, unavailable = RoutingEvidence(
            github, REPOSITORY, search_github=search
        ).recent_match(
            {"created_at": "2026-11-11T12:00:00Z"},
            ["columnview", "getdata"],
            {"expert", "other"},
        )
        self.assertFalse(unavailable)
        urls = [
            urlsplit(request.args[0]) for request in search.get.call_args_list
        ]
        self.assertEqual([url.path for url in urls], ["search/issues"] * 2)
        self.assertEqual(
            [parse_qs(url.query)["q"][0] for url in urls],
            [
                f'repo:{REPOSITORY} is:pr is:merged merged:2026-05-15..2026-11-11 "{term}" in:title,body'
                for term in ("columnview", "getdata")
            ],
        )
        endpoint = f"repos/{REPOSITORY}/pulls"
        self.assertEqual(
            github.get.call_args_list,
            [
                call(f"{endpoint}/2", timeout=6),
                call(f"{endpoint}/1", timeout=6),
                call(f"{endpoint}/1/files?per_page=30", timeout=6),
                call(f"{endpoint}/1/reviews?per_page=100", timeout=6),
            ],
        )
        self.assertEqual(
            (match["login"], match["number"], match["role"]),
            ("expert", 1, "reviewed"),
        )

    def test_cross_component_coordinator_requires_shared_ownership(self):
        issue = {
            "number": 42,
            "state": "open",
            "labels": [],
            "title": "[Tracking] Cloud I/O coordination",
            "body": "## Scope\nChanges in libcudf and pylibcudf. See #10 and #11.",
            "user": {"login": "reporter"},
        }
        config = {
            "repository": REPOSITORY,
            "primary_contact": "vyasr",
            "slack": {"users": {"vyasr": "U01PXPJ5741"}},
        }
        for assignees, expected in [
            (("lead", "lead"), "lead"),
            (("lead", "other"), None),
        ]:
            with self.subTest(assignees=assignees):
                g = Mock()
                g.get.side_effect = [
                    {"assignees": [{"login": login}]} for login in assignees
                ]
                proposal = propose(
                    issue,
                    {"libcudf": "cpp", "pylibcudf": "python"},
                    lambda team: [
                        {"login": login, "type": "User"}
                        for login in ("lead", "other")
                    ],
                    routing_evidence=RoutingEvidence(g, REPOSITORY),
                )
                self.assertEqual(proposal["component"], "Cross-component")
                self.assertIsNone(proposal["suggested_label"])
                self.assertEqual(proposal["first_contact"], expected)
                message = dm_payload(config, proposal)
                self.assertEqual(message["channel"], "U01PXPJ5741")
                self.assertEqual(
                    "Routing decision: vyasr" in message["text"],
                    expected is None,
                )

    def test_native_followup_outranks_python_import_but_requires_native_changes(
        self,
    ):
        issue = {
            "number": 42,
            "state": "open",
            "title": "ORC timestamp values are incorrect",
            "body": (
                "## Describe the bug\n"
                f"This follows up on [the review](https://github.com/{REPOSITORY}/pull/10#discussion_r100).\n"
                "## Steps to reproduce\n"
                "```python\nimport cudf\n```"
            ),
            "labels": [],
            "user": {"login": "reporter"},
            "html_url": f"https://github.com/{REPOSITORY}/issues/42",
        }
        owners = {"Python": "python", "libcudf": "cpp"}
        for extra_path, expected in (
            ("python/cudf/cudf/tests/test_orc.py", "libcudf"),
            ("python/cudf/cudf/io/orc.py", "Python"),
        ):
            with self.subTest(extra_path=extra_path):
                github = Mock()
                github.get.return_value = [
                    {"filename": "cpp/src/io/orc/stripe_data.cu"},
                    {"filename": extra_path},
                ]
                proposal = propose(
                    issue,
                    owners,
                    lambda team: [],
                    routing_evidence=RoutingEvidence(github, REPOSITORY),
                )
                self.assertEqual(proposal["component"], expected)
                github.get.assert_called_once_with(
                    f"repos/{REPOSITORY}/pulls/10/files?per_page=30", timeout=6
                )

    def test_unknown_component_requires_agreement_across_matching_prs(self):
        cpp = [{"filename": "cpp/src/reductions/reduce.cu"}]
        java = [{"filename": "java/src/ColumnView.java"}]
        evidence = RoutingEvidence(Mock(), REPOSITORY)
        work = [
            (10, {"changed_files": 1}, None, cpp, {"count_all"}, 3),
            (11, {"changed_files": 1}, None, cpp, {"count_all"}, 3),
        ]
        with patch.object(evidence, "recent_work", return_value=(work, False)):
            self.assertEqual(
                evidence.infer_component({}, ["count_all"], {"libcudf"}),
                ("libcudf", [10, 11], ["count_all"]),
            )
        work[1] = (11, {"changed_files": 1}, None, java, {"count_all"}, 3)
        with patch.object(evidence, "recent_work", return_value=(work, False)):
            self.assertIsNone(
                evidence.infer_component(
                    {}, ["count_all"], {"libcudf", "Java"}
                )
            )

    def test_explicit_parent_supplies_component_and_eligible_owner(self):
        github = Mock()
        github.get.return_value = {
            "number": 10,
            "labels": [{"name": "Java"}],
            "assignees": [{"login": "coordinator"}],
        }
        issue = {
            "number": 42,
            "state": "open",
            "title": "Feature",
            "body": "Part of #10.",
            "labels": [],
            "user": {"login": "reporter"},
        }
        p = propose(
            issue,
            {"Java": "org/java"},
            lambda team: [{"login": "coordinator", "type": "User"}],
            routing_evidence=RoutingEvidence(github, REPOSITORY),
        )
        self.assertEqual(
            (p["component"], p["first_contact"], p["parent_issue"]),
            ("Java", "coordinator", 10),
        )

    def test_duty_fallback_and_review_report_preserve_existing_assignments(
        self,
    ):
        issue = {"number": 42, "state": "open", "user": {"login": "reporter"}}
        proposal = {
            "issue": 42,
            "title": "A | B",
            "first_contact": None,
            "component": "Java",
            "reason": "No topic-specific match found",
        }
        duty = {"Java": ["outsider"], "repository": ["reporter", "backup"]}
        owners = {"Java": "org/java"}
        team_members = Mock(
            return_value=[
                {"login": "reporter", "type": "User"},
                {"login": "backup", "type": "User"},
            ]
        )
        p = apply_triage_duty(issue, proposal, duty, owners, team_members)
        self.assertEqual(p["first_contact"], "backup")
        self.assertIn("Repository triage duty", p["reason"])
        assigned = apply_triage_duty(
            {**issue, "assignees": [{"login": "current"}]},
            {**proposal, "suppress_dm": True},
            duty,
            owners,
            team_members,
        )
        self.assertIsNone(assigned["first_contact"])
        unresolved = apply_triage_duty(
            issue, {**proposal, "component": None}, duty, owners, team_members
        )
        self.assertIsNone(unresolved["first_contact"])
        report = review_report(REPOSITORY, [p, assigned])
        self.assertIn(
            "[#42](https://github.com/NVIDIA/cudf/issues/42)", report
        )
        self.assertIn("current", report)
        self.assertIn("DM skipped", report)


class DiagnosticsTests(unittest.TestCase):
    def test_lookup_logs_only_fixed_categories(self):
        github = Mock()
        github.get.side_effect = [
            TimeoutExpired(["gh", "private-query"], 6),
            RuntimeError(
                "API rate limit exceeded (HTTP 403): private-response"
            ),
            RuntimeError(
                "You have exceeded a secondary rate limit (HTTP 403)"
            ),
            RuntimeError("Forbidden (HTTP 403): private-response"),
            {"incomplete_results": True},
        ]
        evidence = RoutingEvidence(github, REPOSITORY)
        for stage in (
            "search",
            "pr_details",
            "changed_files",
            "reviews",
            "search",
        ):
            evidence.get(f"private-query-{github.get.call_count}", stage)
        output = io.StringIO()
        with redirect_stdout(output):
            evidence.log_diagnostics()
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(
            {row["category"] for row in rows[1:]},
            {
                "timeout",
                "primary_rate_limit",
                "secondary_rate_limit",
                "http_403",
                "incomplete_results",
            },
        )
        self.assertNotIn("private-", output.getvalue())

    def test_quota_only_succeeds_when_only_core_quota_is_available(self):
        quota = {"limit": 30, "remaining": 15, "used": 15, "reset": 1797000000}
        core_quota = {**quota, "limit": 5000}
        output = io.StringIO()
        with ExitStack() as stack:
            github, search_github = Mock(), Mock()
            clients = stack.enter_context(
                patch("triage.GitHub", side_effect=[github, search_github])
            )
            stack.enter_context(
                patch.dict(
                    "os.environ", {"TRIAGE_SEARCH_TOKEN": "search-token"}
                )
            )
            github.get.return_value = {
                "resources": {
                    "core": core_quota,
                    "search": "unused",
                }
            }
            search_github.get.side_effect = RuntimeError("HTTP 403")
            stack.enter_context(
                patch("sys.argv", ["triage.py", "--diagnostics"])
            )
            post = stack.enter_context(patch("triage.post"))
            token = stack.enter_context(patch("triage.slack_token"))
            stack.enter_context(redirect_stdout(output))
            main()
        post.assert_not_called()
        token.assert_not_called()
        self.assertEqual(clients.call_count, 2)
        clients.assert_called_with(token="search-token")
        github.get.assert_called_once_with("rate_limit", timeout=10)
        search_github.get.assert_called_once_with("rate_limit", timeout=10)
        self.assertEqual(
            [json.loads(line) for line in output.getvalue().splitlines()],
            [
                {"triage_quota_error": "http_403", "credential": "workflow"},
                {"triage_quota": {"core": core_quota}},
            ],
        )

    def test_replay_uses_search_after_workflow_quota_fails(self):
        core = {
            "limit": 5000,
            "remaining": 5000,
            "used": 0,
            "reset": 1797000000,
        }
        quota = {"resources": {"core": core}}
        issue = {
            "number": 42,
            "html_url": f"https://github.com/{REPOSITORY}/issues/42",
            "state": "open",
            "user": {"login": "reporter"},
            "title": "libcudf direct_inner_join",
            "body": "",
            "labels": [],
            "created_at": "2026-12-11T22:18:30Z",
        }
        github = Mock()
        github.get.side_effect = [
            quota,
            issue,
            [{"login": "maintainer", "type": "User"}],
            quota,
        ]
        search = Mock()
        error = RuntimeError("private response (HTTP 403)")
        search.get.side_effect = [error, {"items": []}, error]
        output = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(
                patch("triage.GitHub", side_effect=[github, search])
            )
            stack.enter_context(
                patch.dict(
                    "os.environ", {"TRIAGE_SEARCH_TOKEN": "search-token"}
                )
            )
            stack.enter_context(
                patch(
                    "sys.argv",
                    ["triage.py", "--diagnostics", "--probe-issue", "42"],
                )
            )
            post = stack.enter_context(patch("triage.post"))
            stack.enter_context(redirect_stdout(output))
            main()

        post.assert_not_called()
        self.assertEqual(
            github.get.call_args_list,
            [
                call("rate_limit", timeout=10),
                call(f"repos/{REPOSITORY}/issues/42", timeout=30),
                call(
                    "orgs/NVIDIA/teams/cudf-cpp-codeowners/members?per_page=100",
                    paginate=True,
                    timeout=30,
                ),
                call("rate_limit", timeout=10),
            ],
        )
        before, query, after = search.get.call_args_list
        self.assertEqual(before, call("rate_limit", timeout=10))
        self.assertEqual(after, before)
        url = urlsplit(query.args[0])
        self.assertEqual(url.path, "search/issues")
        self.assertEqual(
            parse_qs(url.query)["q"],
            [
                f'repo:{REPOSITORY} is:pr is:merged merged:2026-06-14..2026-12-11 "direct_inner_join" in:title,body'
            ],
        )
        failure = {"triage_quota_error": "http_403", "credential": "workflow"}
        available = {"triage_quota": {"core": core}}
        self.assertEqual(
            [json.loads(line) for line in output.getvalue().splitlines()],
            [
                failure,
                available,
                {"triage_lookup_attempts": {"search": 1}},
                failure,
                available,
            ],
        )

    def test_quota_failure_redacts_raw_error(self):
        github = Mock()
        github.get.side_effect = RuntimeError("private response (HTTP 403)")
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertFalse(log_quota(github))
        self.assertEqual(
            json.loads(output.getvalue()),
            {"triage_quota_error": "http_403", "credential": "default"},
        )
