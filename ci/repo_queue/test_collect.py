# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check pagination and sampling without GitHub access."""

import json
import os
import unittest
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from collect import GitHub, collect_item, collect_pr_trial, sample


class CollectorTests(unittest.TestCase):
    def test_paginated_arrays_and_nested_check_runs(self):
        for pages, key in [
            ([[{"number": 1}], [{"number": 2}]], None),
            ([{"check_runs": [1]}, {"check_runs": [2]}], "check_runs"),
        ]:
            with self.subTest(key=key), patch("collect.subprocess.run") as run:
                run.return_value = SimpleNamespace(
                    returncode=0, stdout=json.dumps(pages)
                )
                rows = GitHub().get("endpoint", paginate=True, key=key)
                self.assertEqual(len(rows), 2)
                command = run.call_args[0][0]
                self.assertIn("--paginate", command)
                self.assertIn("--slurp", command)
                self.assertEqual(command[3], "GET")

    def test_explicit_token_is_scoped_to_the_client(self):
        with patch.dict(os.environ, {"GH_TOKEN": "default"}, clear=True):
            with patch("collect.subprocess.run") as run:
                run.return_value = SimpleNamespace(returncode=0, stdout="{}")
                GitHub(token="search").get("search/issues")
                self.assertEqual(
                    run.call_args.kwargs["env"]["GH_TOKEN"], "search"
                )
                GitHub().get("rate_limit")
                self.assertIsNone(run.call_args.kwargs["env"])
                self.assertEqual(os.environ["GH_TOKEN"], "default")

    def test_api_failure_does_not_turn_into_empty_results(self):
        with patch("collect.subprocess.run") as run:
            run.return_value = SimpleNamespace(
                returncode=1, stderr="HTTP 401: Bad credentials"
            )
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                GitHub().get("endpoint", paginate=True)

    def test_sample_deduplicates_and_fills_short_strata(self):
        class FakeGitHub:
            def search(self, repository, query, count):
                numbers = [1, 2, 3] if query == "is:pr" else [1]
                return [{"number": number} for number in numbers]

        numbers, queries = sample(FakeGitHub(), "NVIDIA/cudf", 3, "triage")
        self.assertEqual(numbers, [1, 2, 3])
        self.assertEqual(len(queries), 5)

    def test_incomplete_search_is_rejected(self):
        with patch.object(GitHub, "get") as get:
            get.return_value = {"incomplete_results": True, "items": []}
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                GitHub().search("NVIDIA/cudf", "is:pr", 5)

    def test_scope_label_applies_to_every_sample_query_and_fallback(self):
        github = Mock()
        github.search.return_value = []
        sample(github, "NVIDIA/cudf", 25, "triage", "Python")
        queries = [call[0][1] for call in github.search.call_args_list]
        self.assertEqual(len(queries), 6)
        self.assertEqual(queries[-1], 'is:pr label:"Python"')
        for query in queries[:5]:
            self.assertIn('label:"Python"', query)

    def test_graphql_errors_are_not_treated_as_success(self):
        with patch("collect.subprocess.run") as run:
            run.return_value = SimpleNamespace(
                returncode=0, stdout='{"data": null, "errors": ["denied"]}'
            )
            with self.assertRaisesRegex(RuntimeError, "denied"):
                GitHub().graphql("query { viewer { login } }")

    def test_pr_trial_covers_draft_inventory_and_previously_tracked_closure(
        self,
    ):
        github = Mock()

        def response(endpoint, **kwargs):
            if endpoint == "repos/NVIDIA/cudf/pulls?state=open&per_page=100":
                return [
                    {
                        "number": 1,
                        "state": "open",
                        "draft": True,
                        "node_id": "draft-pr",
                    }
                ]
            if endpoint == "repos/NVIDIA/cudf/issues/2":
                return {"number": 2, "state": "closed", "pull_request": {}}
            raise AssertionError(endpoint)

        github.get.side_effect = response
        items = collect_pr_trial(github, "NVIDIA/cudf", [1, 2])
        self.assertEqual([item["issue"]["number"] for item in items], [1, 2])
        self.assertEqual(items[0]["pull_request"]["node_id"], "draft-pr")
        self.assertEqual(items[1]["issue"]["state"], "closed")
        github.get.assert_has_calls(
            [
                call(
                    "repos/NVIDIA/cudf/pulls?state=open&per_page=100",
                    paginate=True,
                ),
                call("repos/NVIDIA/cudf/issues/2"),
            ]
        )
        self.assertEqual(github.get.call_count, 2)

    def test_incremental_trial_refetches_changed_expired_and_missing_prs(self):
        def row(number):
            return {
                "number": number,
                "node_id": str(number),
                "updated_at": "2026-12-01T03:00:00Z",
                "state": "open",
                "draft": False,
                "title": "Example",
                "head": {"sha": "head"},
                "base": {"ref": "main"},
                "labels": [],
                "requested_reviewers": [],
                "requested_teams": [],
            }

        previous = {
            n: {
                "issue": row(n),
                "pull_request": {**row(n), "mergeable": True},
                "observed_at": "2026-12-01T04:00:00Z",
            }
            for n in range(1, 6)
        }
        previous[3]["observed_at"] = "2026-11-30T05:00:00Z"
        previous[5]["pull_request"]["mergeable"] = False
        inventory = [deepcopy(previous[n]["issue"]) for n in (1, 2, 3, 5)]
        inventory[1]["requested_reviewers"].append({"login": "new-reviewer"})
        github = Mock()
        github.get.return_value = inventory
        with patch(
            "collect.collect_item", side_effect=lambda _, repo, n, **kw: n
        ) as collect:
            result = collect_pr_trial(
                github,
                "NVIDIA/cudf",
                [4],
                previous=previous,
                now=datetime(2026, 12, 1, 5, tzinfo=timezone.utc),
            )
        self.assertEqual(result, [previous[1], 2, 3, 4, 5])
        self.assertEqual(
            {call.args[2] for call in collect.call_args_list}, {2, 3, 4, 5}
        )

    def test_collector_includes_paginated_inline_replies(self):
        github = GitHub()
        issue = {"number": 1, "pull_request": {}}
        pr = {"head": {"sha": "head"}}
        reply = {"user": {"login": "author"}}

        def response(endpoint, **kwargs):
            if endpoint == "repos/NVIDIA/cudf/issues/1":
                return issue
            if endpoint == "repos/NVIDIA/cudf/pulls/1":
                return pr
            if endpoint == "repos/NVIDIA/cudf/commits/head":
                return {"author": {"login": "author"}}
            if endpoint == "repos/NVIDIA/cudf/pulls/1/comments?per_page=100":
                self.assertTrue(kwargs["paginate"])
                return [reply]
            return []

        with patch.object(github, "get", side_effect=response):
            result = collect_item(github, "NVIDIA/cudf", 1)
        self.assertEqual(result["review_comments"], [reply])
        self.assertEqual(result["head_commit_author"], "author")
        self.assertEqual(result["warnings"], [])


if __name__ == "__main__":
    unittest.main()
