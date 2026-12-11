# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise independent ownership and notification clocks without sending."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from actions import (
    add_business_days,
    notification_recipients,
    notification_state,
    preview,
    slack_text,
)
from report import make_report
from test_report import NOW, POLICY, REQUESTED, REVIEWED, item, request, review

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def python_item():
    result = item()
    result["issue"]["labels"].append({"name": "Python"})
    return result


def snapshot(data):
    return {
        "schema_version": 1,
        "repository": "NVIDIA/cudf",
        "collected_at": NOW,
        "selection": {"mode": "sample"},
        "items": [data],
    }


class ActionTests(unittest.TestCase):
    def test_component_labels_preserve_python_and_enable_cpp(self):
        for labels, expected in [
            (["libcudf"], "C++"),
            (["Python", "libcudf"], "Python"),
            (["libcudf", "Python"], "Python"),
        ]:
            with self.subTest(labels=labels):
                data = python_item()
                data["issue"]["labels"] = [{"name": label} for label in labels]
                request(data, "reviewer")
                actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
                self.assertTrue(actions)
                for action in actions:
                    self.assertEqual(action["component"], expected)
                    self.assertEqual(
                        action["project_fields"]["Component"], expected
                    )

    def test_full_trial_late_review_boundary_with_and_without_prior_review(
        self,
    ):
        config = deepcopy(CONFIG)
        config["scope"]["all_open_prs"] = True
        config["slack"]["users"]["reviewer"] = "U123"
        state = {
            "fields": [
                {"name": "Attention", "options": [{"name": "Late review"}]}
            ],
            "views": [{"name": "Late reviews", "number": 6}],
        }
        for earlier_review in (False, True):
            with self.subTest(earlier_review=earlier_review):
                data = item()
                data["issue"]["labels"] = []
                if earlier_review:
                    review(
                        data,
                        "CHANGES_REQUESTED",
                        who="reviewer",
                        at="2026-11-04T12:00:00Z",
                    )
                request(data)
                saved = snapshot(data)
                saved["collected_at"] = "2026-11-12T12:00:00Z"
                plan = preview(saved, POLICY, config, state)
                at_boundary = next(
                    a for a in plan["actions"] if a["kind"] == "Review"
                )
                self.assertEqual(at_boundary["notification"]["kind"], "none")
                self.assertEqual(
                    at_boundary["project_fields"]["Attention"], "On track"
                )
                saved["collected_at"] = "2026-11-12T12:00:01Z"
                plan = preview(saved, POLICY, config, state)
                late = next(
                    a for a in plan["actions"] if a["kind"] == "Review"
                )
                self.assertEqual(late["component"], "Unclassified")
                self.assertEqual(late["notification"]["kind"], "initial")
                self.assertEqual(
                    late["project_fields"]["Attention"], "Late review"
                )
                self.assertIn(
                    "<https://github.com/reviewer|@reviewer>",
                    late["slack_preview"],
                )
                self.assertNotIn("<@U123>", late["slack_preview"])
                self.assertLess(
                    late["slack_preview"].index("|Late reviews>"),
                    late["slack_preview"].index("|Source issue/PR>"),
                )

    def test_bot_changes_requests_route_to_a_human(self):
        data = python_item()
        data["issue"]["user"] = {"login": "dependabot[bot]", "type": "Bot"}
        review(data, "CHANGES_REQUESTED", who="human")
        action = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        self.assertEqual(
            (action["kind"], action["owner"]),
            ("Clarify handoff", CONFIG["primary_contact"]),
        )
        self.assertIn("dependabot[bot]", action["description"])
        self.assertNotIn("author_inactivity_days", action)

    def test_report_and_board_share_history_aware_author_clock(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED", who="reviewer")
        first = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        data["pull_request"]["head"]["sha"] = "new-head"
        data["head_commit_author"] = "author"
        saved = snapshot(data)
        saved["collected_at"] = "2026-11-23T12:00:00Z"
        data["observed_at"] = "2026-11-23T11:59:00Z"
        data["timeline"].append(
            {
                "event": "commented",
                "user": {"login": "author"},
                "created_at": data["observed_at"],
            }
        )
        history = [first]
        action = preview(saved, POLICY, CONFIG, routing_history=history)[
            "actions"
        ][0]
        report = make_report(saved, POLICY, routing_history=history)["items"][
            0
        ]
        self.assertEqual(
            action["last_author_activity_at"], data["observed_at"]
        )
        for field in ("last_author_activity_at", "age_days", "overdue"):
            self.assertEqual(action[field], report[field])
        later = make_report(saved, POLICY, "2026-11-24T12:00:00Z", history)[
            "items"
        ][0]
        self.assertAlmostEqual(later["age_days"], 1 + 60 / 86400)
        standalone = make_report(saved, POLICY)["items"][0]
        self.assertTrue(
            any(
                "No routing history" in message
                for message in standalone["uncertainty"]
            )
        )

    def test_unrequested_changes_reviewer_keeps_author_owner_after_reply(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED", who="unsolicited")
        first = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        data["timeline"].append(
            {
                "event": "commented",
                "created_at": NOW,
                "user": {"login": "author"},
            }
        )
        action = preview(
            snapshot(data), POLICY, CONFIG, routing_history=[first]
        )["actions"][0]
        self.assertEqual(
            (action["kind"], action["owner"]), ("Respond", "author")
        )
        self.assertEqual(action["key"], first["key"])
        self.assertEqual(action["last_author_activity_at"], NOW)
        self.assertEqual(action["notification"]["kind"], "none")

    def test_author_inactivity_escalates_after_strictly_more_than_fourteen_days(
        self,
    ):
        action = {
            "key": "key",
            "last_author_activity_at": "2026-11-01T12:00:00Z",
            "author_inactivity_days": 14,
        }
        self.assertEqual(
            notification_state(action, CONFIG, {}, "2026-11-15T12:00:00Z")[
                "kind"
            ],
            "none",
        )
        result = notification_state(action, CONFIG, {}, "2026-11-15T12:00:01Z")
        self.assertEqual(result["kind"], "escalation")
        history = {
            "key": {
                "first_notified_at": "2026-11-15T12:00:01Z",
                "last_notified_at": "2026-11-15T12:00:01Z",
                "escalated_at": "2026-11-15T12:00:01Z",
            }
        }
        self.assertEqual(
            notification_state(
                action, CONFIG, history, "2026-11-16T12:00:00Z"
            )["kind"],
            "none",
        )
        self.assertEqual(
            notification_state(
                action, CONFIG, history, "2026-11-19T12:00:00Z"
            )["kind"],
            "reminder",
        )
        action["last_author_activity_at"] = "2026-11-20T12:00:00Z"
        self.assertEqual(
            notification_state(
                action, CONFIG, history, "2026-11-25T12:00:00Z"
            )["kind"],
            "none",
        )
        self.assertEqual(
            notification_state(
                action, CONFIG, history, "2026-12-05T12:00:00Z"
            )["kind"],
            "escalation",
        )

    def test_reviewer_and_bot_activity_do_not_reset_author_inactivity(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        for who in ["reviewer", "robot[bot]"]:
            data["timeline"].append(
                {
                    "event": "commented",
                    "created_at": NOW,
                    "user": {"login": who},
                }
            )
        saved = snapshot(data)
        saved["collected_at"] = "2026-11-21T12:00:00Z"
        action = preview(saved, POLICY, CONFIG)["actions"][0]
        self.assertEqual(action["last_author_activity_at"], REVIEWED)
        self.assertEqual(action["notification"]["kind"], "escalation")
        self.assertIn("<@U01PXPJ5741>", action["slack_preview"])
        self.assertIn("author retains ownership", action["slack_preview"])
        self.assertEqual(notification_recipients(action, CONFIG), ["vyasr"])
        self.assertIn(
            "<https://github.com/author|@author>", action["slack_preview"]
        )

    def test_commit_authorship_does_not_prove_who_pushed(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        first = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        data["pull_request"]["head"]["sha"] = "maintainer-rebased-head"
        data["head_commit_author"] = "author"
        saved = snapshot(data)
        saved["collected_at"] = "2026-11-21T12:00:00Z"
        action = preview(saved, POLICY, CONFIG, routing_history=[first])[
            "actions"
        ][0]
        self.assertEqual(action["key"], first["key"])
        self.assertEqual(action["last_author_activity_at"], REVIEWED)
        self.assertTrue(action["overdue"])
        self.assertTrue(
            any("push actor" in note for note in action["uncertainty"])
        )

    def test_missing_mappings_only_include_actual_recipients(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        saved = snapshot(data)
        self.assertEqual(
            preview(saved, POLICY, CONFIG)["missing_slack_mappings"], []
        )
        saved["collected_at"] = "2026-11-25T12:00:00Z"
        config = deepcopy(CONFIG)
        config["slack"]["users"].pop("vyasr")
        self.assertEqual(
            preview(saved, POLICY, config)["missing_slack_mappings"], ["vyasr"]
        )

    def test_future_routing_history_is_rejected_before_aging(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        action = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        for field in ("source_observed_at", "last_author_activity_at"):
            future = {**action, field: "2026-12-01T00:00:00Z"}
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "--routing-history"):
                    preview(
                        snapshot(data),
                        POLICY,
                        CONFIG,
                        routing_history=[future],
                    )
                with self.assertRaisesRegex(ValueError, "--routing-history"):
                    make_report(
                        snapshot(data),
                        POLICY,
                        "2026-12-02T00:00:00Z",
                        [future],
                    )

    def test_consumed_rerequest_and_withdrawal_have_distinct_ownership(self):
        for response, expected in (
            (False, ["Respond"]),
            (True, ["Clarify handoff"]),
        ):
            with self.subTest(response=response):
                data = python_item()
                review(data, "CHANGES_REQUESTED")
                request(data, at="2026-11-10T12:00:00Z")
                data["pull_request"]["requested_reviewers"] = []
                if response:
                    review(data, "COMMENTED", at="2026-11-11T12:00:00Z")
                data["timeline"].append(
                    {
                        "event": "review_request_removed",
                        "created_at": NOW,
                        "requested_reviewer": {"login": "reviewer"},
                    }
                )
                plan = preview(snapshot(data), POLICY, CONFIG)
                self.assertEqual(
                    [a["kind"] for a in plan["actions"]], expected
                )
                if not response:
                    self.assertEqual(plan["actions"][0]["owner"], "author")

    def test_latest_withdrawn_rerequest_returns_author_after_prior_comment_review(
        self,
    ):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        request(data, at="2026-11-08T12:00:00Z")
        review(data, "COMMENTED", at="2026-11-09T12:00:00Z")
        request(data, at="2026-11-10T12:00:00Z")
        data["pull_request"]["requested_reviewers"] = []
        data["timeline"].append(
            {
                "event": "review_request_removed",
                "created_at": "2026-11-11T12:00:00Z",
                "requested_reviewer": {"login": "reviewer"},
            }
        )
        review(data, "COMMENTED", at=NOW)
        action = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        self.assertEqual(
            (action["kind"], action["owner"]), ("Respond", "author")
        )

    def test_consumed_comment_review_does_not_revive_changes_request(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        request(data, at="2026-11-10T12:00:00Z")
        review(data, "COMMENTED", at="2026-11-11T12:00:00Z")
        data["pull_request"]["requested_reviewers"] = []
        self.assertNotIn(
            "Respond",
            [
                a["kind"]
                for a in preview(snapshot(data), POLICY, CONFIG)["actions"]
            ],
        )

    def test_current_request_without_timeline_suppresses_definite_author_handoff(
        self,
    ):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        data["pull_request"]["requested_reviewers"] = [{"login": "reviewer"}]
        action = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        self.assertEqual(action["kind"], "Review")
        self.assertIsNone(action["overdue"])
        self.assertTrue(
            any(
                "collection may have raced" in n for n in action["uncertainty"]
            )
        )

    def test_incomplete_reply_history_preserves_owner_but_prevents_escalation(
        self,
    ):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        del data["review_comments"]
        saved = snapshot(data)
        saved["collected_at"] = "2026-12-05T12:00:00Z"
        action = preview(saved, POLICY, CONFIG)["actions"][0]
        self.assertEqual(action["owner"], "author")
        self.assertIsNone(action["overdue"])
        self.assertEqual(action["notification"]["kind"], "none")

    def test_confirmed_conflict_routes_concrete_action_to_author(self):
        data = python_item()
        review(data, "APPROVED")
        data["pull_request"]["mergeable"] = False
        actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
        self.assertEqual(
            [(a["kind"], a["owner"]) for a in actions],
            [("Resolve conflicts", "author")],
        )
        self.assertEqual(actions[0]["since"], NOW)
        self.assertFalse(actions[0]["overdue"])

    def test_conflict_does_not_hide_independent_requested_reviews(self):
        data = python_item()
        request(data, "other")
        data["pull_request"]["mergeable"] = False
        actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
        self.assertEqual(
            {(a["kind"], a["owner"]) for a in actions},
            {("Resolve conflicts", "author"), ("Review", "other")},
        )

    def test_failed_ci_and_unknown_mergeability_do_not_assign_author_work(
        self,
    ):
        for mergeable in [True, None]:
            data = python_item()
            review(data, "APPROVED")
            data["pull_request"]["mergeable"] = mergeable
            data["check_runs"] = [
                {
                    "name": "build",
                    "conclusion": "failure",
                    "status": "completed",
                }
            ]
            actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
            self.assertEqual(
                [(a["kind"], a["owner"]) for a in actions],
                [("Inspect blockers", "vyasr")],
            )

    def test_bot_author_conflict_requires_human_routing(self):
        data = python_item()
        review(data, "APPROVED")
        data["issue"]["user"] = {"login": "automation[bot]", "type": "Bot"}
        data["pull_request"]["mergeable"] = False
        actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
        self.assertEqual(
            [(a["kind"], a["owner"]) for a in actions],
            [("Inspect blockers", "vyasr")],
        )

    def test_conflict_clock_survives_refresh_and_unknown_mergeability(self):
        data = python_item()
        review(data, "APPROVED")
        data["pull_request"]["mergeable"] = False
        first = preview(snapshot(data), POLICY, CONFIG)["actions"]
        later = snapshot(data)
        later["collected_at"] = "2026-12-02T12:00:00Z"
        for mergeable in [False, None]:
            later["items"][0]["pull_request"]["mergeable"] = mergeable
            actions = preview(later, POLICY, CONFIG, routing_history=first)[
                "actions"
            ]
            self.assertEqual(actions[0]["key"], first[0]["key"])
            self.assertEqual(actions[0]["since"], NOW)
            self.assertTrue(actions[0]["overdue"])
            self.assertEqual(actions[0]["kind"], "Resolve conflicts")

    def test_reviewers_have_independent_cards_and_clocks(self):
        data = python_item()
        request(data, "first", REQUESTED)
        request(data, "second", REVIEWED)
        plan = preview(snapshot(data), POLICY, CONFIG)
        actions = {action["owner"]: action for action in plan["actions"]}
        self.assertEqual(set(actions), {"first", "second"})
        self.assertEqual(actions["first"]["since"], REQUESTED)
        self.assertEqual(actions["second"]["since"], REVIEWED)
        self.assertNotEqual(actions["first"]["key"], actions["second"]["key"])

    def test_author_action_does_not_hide_another_reviewers_request(self):
        data = python_item()
        review(data, "CHANGES_REQUESTED")
        request(data, "other", NOW)
        actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
        self.assertEqual(
            {(action["kind"], action["owner"]) for action in actions},
            {("Respond", "author"), ("Review", "other")},
        )

    def test_team_only_request_routes_to_primary_for_named_reviewer(self):
        for label, team in [
            ("Python", "cudf-python-codeowners"),
            ("libcudf", "cudf-cpp-codeowners"),
            ("libcudf", "cudf-cmake-codeowners"),
        ]:
            with self.subTest(team=team):
                data = python_item()
                data["issue"]["labels"] = [{"name": label}]
                data["pull_request"]["requested_teams"] = [{"slug": team}]
                data["timeline"] = [
                    {
                        "event": "review_requested",
                        "created_at": REQUESTED,
                        "requested_team": {"slug": team},
                    }
                ]
                actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
                self.assertEqual(len(actions), 1)
                self.assertEqual(actions[0]["owner"], "vyasr")
                self.assertEqual(actions[0]["kind"], "Assign reviewer")
                request(data, "named")
                actions = preview(snapshot(data), POLICY, CONFIG)["actions"]
                self.assertEqual(
                    [action["owner"] for action in actions], ["named"]
                )

    def test_unlabeled_and_unsupported_work_require_component_classification(
        self,
    ):
        for labels in ([], [{"name": "Java"}]):
            with self.subTest(labels=labels):
                data = item()
                data["issue"]["labels"] = labels
                request(data)
                result = preview(snapshot(data), POLICY, CONFIG)
                self.assertEqual(result["actions"], [])
                self.assertIn(
                    "No confirmed configured component",
                    result["omitted"][0]["reason"],
                )

    def test_drafts_do_not_create_routine_actions(self):
        data = python_item()
        data["pull_request"]["draft"] = True
        self.assertEqual(
            preview(snapshot(data), POLICY, CONFIG)["actions"], []
        )

    def test_unknown_request_time_does_not_start_reminders(self):
        data = python_item()
        request(data)
        data["timeline"] = []
        action = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        self.assertEqual(action["attention"], "Unknown age")
        self.assertEqual(action["notification"]["kind"], "none")

    def test_importing_an_old_wait_never_creates_an_immediate_escalation(self):
        data = python_item()
        request(data)
        action = preview(snapshot(data), POLICY, CONFIG)["actions"][0]
        self.assertTrue(action["overdue"])
        self.assertEqual(action["notification"]["kind"], "initial")
        self.assertIsNone(action["notification"]["escalate_on"])
        self.assertIsNone(action["project_fields"]["Escalate on"])

    def test_reminder_uses_successful_delivery_and_business_time(self):
        action = {"key": "key", "overdue": True}
        history = {"key": {"first_notified_at": "2026-11-13T12:00:00Z"}}
        result = notification_state(action, CONFIG, history, NOW)
        self.assertEqual(result["kind"], "none")
        self.assertEqual(result["follow_up"], "2026-11-18T12:00:00+00:00")
        result = notification_state(
            action, CONFIG, history, "2026-11-18T12:00:00Z"
        )
        self.assertEqual(result["kind"], "reminder")

    def test_weekend_start_uses_same_business_clock_as_aging(self):
        self.assertEqual(
            add_business_days("2026-11-14T12:00:00Z", 3),
            "2026-11-19T00:00:00+00:00",
        )

    def test_escalation_after_one_week_does_not_repeat_and_consolidates_mentions(
        self,
    ):
        data = python_item()
        review(data, "APPROVED")
        plan = preview(snapshot(data), POLICY, CONFIG)
        action = plan["actions"][0]
        history = {
            action["key"]: {"first_notified_at": "2026-11-09T12:00:00Z"}
        }
        action = preview(snapshot(data), POLICY, CONFIG, history=history)[
            "actions"
        ][0]
        self.assertEqual(action["notification"]["kind"], "escalation")
        self.assertEqual(
            slack_text(action, CONFIG, None).count("<@U01PXPJ5741>"), 1
        )
        history[action["key"]].update(escalated_at=NOW, last_notified_at=NOW)
        action = preview(snapshot(data), POLICY, CONFIG, history=history)[
            "actions"
        ][0]
        self.assertEqual(action["notification"]["kind"], "none")

    def test_new_revision_preserves_request_identity_but_rerequest_does_not(
        self,
    ):
        data = python_item()
        request(data)
        original = preview(snapshot(data), POLICY, CONFIG)["actions"][0]["key"]
        data["pull_request"]["head"]["sha"] = "updated-head"
        self.assertEqual(
            preview(snapshot(data), POLICY, CONFIG)["actions"][0]["key"],
            original,
        )
        data["timeline"][0]["created_at"] = REVIEWED
        self.assertNotEqual(
            preview(snapshot(data), POLICY, CONFIG)["actions"][0]["key"],
            original,
        )

    def test_previews_are_repeatable_and_expose_unmapped_recipients(self):
        data = python_item()
        request(data)
        saved = snapshot(data)
        before = deepcopy(saved)
        first = preview(saved, POLICY, CONFIG)
        self.assertEqual(first, preview(saved, POLICY, CONFIG))
        self.assertEqual(saved, before)
        self.assertEqual(first["missing_slack_mappings"], ["reviewer"])
        self.assertIn(
            "Slack mapping needed", first["actions"][0]["slack_preview"]
        )


if __name__ == "__main__":
    unittest.main()
