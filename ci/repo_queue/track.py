#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refresh selected PRs, synchronize Project cards, and optionally deliver to a test DM."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
import uuid
from copy import deepcopy
from pathlib import Path

from actions import notification_recipients, preview
from collect import GitHub, collect_item, collect_pr_trial, timestamp
from progress import record_stage
from project import plan_setup, read_project
from report import parse_time
from selection import validate_numbers
from slack_dm_test import SlackRejected, payload, post, recipient, slack_token
from storage import save_json
from sync import ProjectCards

ROOT = Path(__file__).parent
TRIAL_NEW_CARD_LIMIT = 30
TRIAL_INITIAL_CARD_LIMIT = 12
TRIAL_DM_LIMIT = 10
TRIAL_REFRESH_MUTATION_LIMIT = 425


def delivery_history(cards, route):
    return {
        key: card["data"]["deliveries"].get(route, {})
        for key, card in cards.cards.items()
    }


def delivery_card(cards, key):
    card = cards.cards[key]
    if card["item"]["isArchived"]:
        raise RuntimeError(
            "Restore archived Project card before recovering delivery: " + key
        )
    return card


def acknowledge(cards, key, route, pending, receipt):
    card = delivery_card(cards, key)
    data = deepcopy(card["data"])
    record = data["deliveries"][route]
    if record.get("pending") and record["pending"]["id"] != pending["id"]:
        raise RuntimeError("Delivery intent changed during acknowledgement")
    record.setdefault("first_notified_at", receipt["sent_at"])
    record["last_notified_at"] = receipt["sent_at"]
    record.setdefault("thread_ts", receipt["ts"])
    record["channel"] = receipt["channel"]
    if pending["kind"] == "escalation":
        record["escalated_at"] = receipt["sent_at"]
    thread = (
        cards.config["slack"]["workspace_url"]
        + "/archives/"
        + record["channel"]
        + "/p"
        + record["thread_ts"].replace(".", "")
    )
    # Keep intent durable until both the native link and acknowledgement are saved.
    cards.save(key, deepcopy(card["data"]), {"Slack thread": thread})
    record.pop("pending", None)
    cards.save(key, data, {})


def retry_project_write(cards, operation):
    # Re-read after failures: a timed-out mutation may have reached the server.
    for attempt in range(3):
        try:
            if attempt:
                cards.refresh()
            operation()
            return
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(0.2 * (attempt + 1))


def acknowledge_with_retry(cards, key, route, pending, receipt):
    retry_project_write(
        cards, lambda: acknowledge(cards, key, route, pending, receipt)
    )


def clear_rejected_delivery(cards, key, route, pending):
    data = deepcopy(delivery_card(cards, key)["data"])
    record = data["deliveries"][route]
    if not record.get("pending"):
        return
    if record["pending"]["id"] != pending["id"]:
        raise RuntimeError("Delivery intent changed during rejection cleanup")
    record.pop("pending")
    cards.save(key, data, {})


def recover_receipts(cards, route, journal):
    unresolved = []
    for key, card in list(cards.cards.items()):
        pending = card["data"]["deliveries"].get(route, {}).get("pending")
        if not pending:
            continue
        delivery_card(cards, key)
        receipt = journal.get(pending["id"])
        if receipt:
            acknowledge_with_retry(cards, key, route, pending, receipt)
        else:
            unresolved.append(key)
    return unresolved


def inactive_card(card):
    return card.get("item", {}).get("isArchived", False) or card.get(
        "values", {}
    ).get("Status") in {
        "Complete",
        "Deferred",
    }


def due_order(action, as_of):
    notification = action["notification"]
    due = {
        "escalation": notification.get("escalate_on"),
        "reminder": notification.get("follow_up"),
        "initial": action["since"],
    }.get(notification["kind"])
    # Keep older handoffs and scheduled follow-ups ahead of newly due work.
    return parse_time(due or as_of), action["key"]


def send_notifications(
    cards,
    plan,
    route,
    member,
    token,
    journal,
    journal_path,
    *,
    clock=None,
    post_message=None,
    limit=None,
    heading="DM PREVIEW — for the primary contact; no action requested",
):
    clock = clock or timestamp
    post_message = post_message or post
    sent = []
    actions = plan["actions"]
    if limit is not None:
        actions = sorted(
            actions, key=lambda action: due_order(action, plan["as_of"])
        )
    for action in actions:
        if limit is not None and len(sent) >= limit:
            break
        key = action["key"]
        if key not in cards.cards and key in cards.deferred_creations:
            continue
        card = cards.cards[key]
        if inactive_card(card):
            continue
        kind = action["notification"]["kind"]
        if kind == "none":
            continue
        data = deepcopy(card["data"])
        record = data["deliveries"].setdefault(route, {})
        if record.get("pending"):
            raise RuntimeError(
                "Unresolved delivery; inspect the DM before retrying: " + key
            )
        pending = {
            "id": str(uuid.uuid4()),
            "kind": kind,
            "prepared_at": clock(),
        }
        record["pending"] = pending
        # Persist intent before sending; an uncertain attempt must never be retried blindly.
        cards.save(key, data, {})
        text = f"*{heading}*\n"
        text += action["slack_preview"]
        database_id = card["item"].get("fullDatabaseId")
        if database_id:
            text += f"\n<{cards.config['project']['url']}?pane=issue&itemId={database_id}|Project action card>"
        text += "\nTest delivery history is separate from production reminders and escalations."
        # Always resolve the configured contact's DM, even if stored history is damaged.
        try:
            response = post_message(
                token, payload(member, text, record.get("thread_ts"))
            )
        except SlackRejected:
            retry_project_write(
                cards,
                lambda: clear_rejected_delivery(cards, key, route, pending),
            )
            raise
        receipt = {**response, "sent_at": clock()}
        journal[pending["id"]] = receipt
        # This receipt repairs reruns that reuse the same output directory.
        save_json(journal_path, journal)
        print(json.dumps({"delivered": kind}), flush=True)
        acknowledge_with_retry(cards, key, route, pending, receipt)
        sent.append(key)
    return sent


def load_evidence(path, repository):
    try:
        cached = json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}
    if (
        not isinstance(cached, dict)
        or cached.get("schema_version") != 1
        or cached.get("repository") != repository
        or cached.get("selection") != {"mode": "all-open-prs"}
    ):
        return {}
    return {
        item["issue"]["number"]: item
        for item in cached["items"]
        if item.get("pull_request", {}).get("state") == "open"
        and not item["pull_request"]["draft"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--numbers", type=int, nargs="+")
    selection.add_argument("--all-open-prs", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--policy", type=Path, default=ROOT / "policy.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--apply", action="store_true", help="Synchronize Project draft cards"
    )
    parser.add_argument(
        "--send-dm",
        action="store_true",
        help="Deliver only to the primary contact's bot DM",
    )
    parser.add_argument(
        "--reuse-evidence",
        action="store_true",
        help="Reuse recent PR evidence from this private output directory",
    )
    args = parser.parse_args()
    if args.reuse_evidence and (not args.all_open_prs or args.send_dm):
        parser.error(
            "--reuse-evidence requires --all-open-prs without --send-dm"
        )
    if args.send_dm and not args.apply:
        parser.error("--send-dm requires --apply")
    if args.numbers is not None:
        try:
            validate_numbers(args.numbers)
        except ValueError as error:
            parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.reuse_evidence and args.output_dir.stat().st_mode & 0o077:
        parser.error("--reuse-evidence requires a private output directory")
    record_stage(args.output_dir, "configuration")
    config = json.loads(args.config.read_text())
    policy = json.loads(args.policy.read_text())
    if args.all_open_prs:
        config["scope"]["all_open_prs"] = True
    member = recipient(config)
    route = "dm-test:" + member
    with (args.output_dir / "track.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        github = GitHub()
        record_stage(args.output_dir, "project_read")
        state = read_project(github, config["project"])
        if args.all_open_prs and args.apply:
            if state["public"]:
                raise ValueError(
                    "The repository-wide trial requires a private Project"
                )
            missing_schema = [
                change
                for change in plan_setup(
                    state,
                    json.loads((ROOT / "project_schema.json").read_text()),
                    (ROOT / "PROJECT.md").read_text(),
                )
                if change["kind"] != "metadata"
            ]
            if missing_schema:
                raise ValueError(
                    "Apply the Project schema migration before refreshing the full trial"
                )
        cards = ProjectCards(
            github,
            config,
            state,
            args.apply,
            new_card_limit=TRIAL_NEW_CARD_LIMIT if args.all_open_prs else None,
            mutation_limit=TRIAL_REFRESH_MUTATION_LIMIT
            if args.all_open_prs
            else None,
        )
        journal_path = args.output_dir / "dm-receipts.json"
        journal = (
            json.loads(journal_path.read_text())
            if journal_path.exists()
            else {}
        )
        if args.apply:
            record_stage(args.output_dir, "receipt_recovery")
            unresolved = recover_receipts(cards, route, journal)
            if args.send_dm and unresolved:
                raise RuntimeError(
                    "Uncertain sends without local receipts. Inspect the DM and resolve these records before retrying: "
                    + ", ".join(unresolved)
                )
        token = None
        if args.send_dm:
            token = slack_token()
        record_stage(args.output_dir, "source_collection")
        started_at = timestamp()
        evidence_path = args.output_dir / "reusable-evidence.json"
        previous = (
            load_evidence(evidence_path, config["repository"])
            if args.reuse_evidence
            else {}
        )
        if args.all_open_prs:
            items = collect_pr_trial(
                github,
                config["repository"],
                cards.previously_tracked(),
                previous=previous,
            )
        else:
            items = [
                collect_item(github, config["repository"], number)
                for number in args.numbers
            ]
        snapshot = {
            "schema_version": 1,
            "repository": config["repository"],
            "started_at": started_at,
            "selection": {
                "mode": "all-open-prs" if args.all_open_prs else "explicit"
            },
            "items": items,
            "collected_at": timestamp(),
        }
        save_json(args.output_dir / "snapshot.json", snapshot)
        plan = preview(
            snapshot,
            policy,
            config,
            state,
            history=delivery_history(cards, route),
            routing_history=cards.routing_history(),
        )
        record_stage(args.output_dir, "project_sync")
        if args.all_open_prs:
            cards.reconcile_inventory(snapshot)
            if len(cards.changes) > 100:
                # Reserve most of the first write budget for the native inventory.
                cards.new_card_limit = TRIAL_INITIAL_CARD_LIMIT
        cards.reconcile(plan, snapshot)
        dm_plan = preview(
            snapshot,
            policy,
            config,
            state,
            delivery_history(cards, route),
            cards.routing_history(),
        )
        save_json(args.output_dir / "dm-plan.json", dm_plan)
        save_json(
            args.output_dir / "routing-history.json", cards.routing_history()
        )
        summary = {
            "project": config["project"]["url"],
            "dm_recipient": member,
            "applied": args.apply,
            "changes": cards.changes,
            "sent": [],
        }
        if args.all_open_prs:
            summary["inventory_open_prs"] = sum(
                item.get("pull_request", {}).get("state") == "open"
                for item in items
            )
            if args.reuse_evidence:
                summary["reused_pr_evidence"] = sum(
                    item is previous.get(item["issue"]["number"])
                    for item in items
                )
            summary["action_cards_deferred"] = len(cards.deferred_creations)
            due = [
                action["key"]
                for action in dm_plan["actions"]
                if action["notification"]["kind"] != "none"
                and not inactive_card(cards.cards.get(action["key"], {}))
            ]
            summary["due_previews"] = len(due)
            summary["previews_admitted_for_delivery"] = min(
                TRIAL_DM_LIMIT, len(set(due) - cards.deferred_creations)
            )
        if args.send_dm:
            record_stage(args.output_dir, "slack_delivery")
        if args.send_dm and not args.all_open_prs:
            mapped = {login.casefold() for login in config["slack"]["users"]}
            missing = {
                login
                for action in dm_plan["actions"]
                if not cards.cards[action["key"]]["item"]["isArchived"]
                and cards.cards[action["key"]]["values"].get("Status")
                not in {"Complete", "Deferred"}
                for login in notification_recipients(action, config)
                if login.casefold() not in mapped
            }
            if missing:
                raise ValueError(
                    "Resolve Slack mappings before sending: "
                    + ", ".join(sorted(missing))
                )
        if args.send_dm:
            # The independent DM cap reserves room to persist delivery intents
            # and receipts even if refresh consumed its entire mutation budget.
            cards.mutation_limit = None
            summary["sent"] = send_notifications(
                cards,
                dm_plan,
                route,
                member,
                token,
                journal,
                journal_path,
                limit=TRIAL_DM_LIMIT if args.all_open_prs else None,
            )
        if args.apply:
            record_stage(args.output_dir, "verification")
            verified = ProjectCards(github, config, state)
            if args.all_open_prs:
                verified.reconcile_inventory(snapshot)
            verified.reconcile(plan, snapshot)
            differences = [
                change
                for change in verified.changes
                if change.get("key") not in cards.deferred_creations
            ]
            if differences:
                raise RuntimeError(
                    "Project read-back differs from the plan: "
                    + json.dumps(differences)
                )
            summary["verified"] = True
        if args.reuse_evidence:
            # A failed or interrupted refresh must leave the last good evidence intact.
            save_json(evidence_path, snapshot)
        save_json(args.output_dir / "result.json", summary)
        record_stage(args.output_dir, "complete")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        sys.exit(str(error))
