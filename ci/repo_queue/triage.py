#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Propose issue routing locally or send a private preview for a new issue."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from subprocess import TimeoutExpired

from collect import GitHub, timestamp
from report import escape
from selection import validate_numbers
from slack_dm_test import payload, post, recipient, slack_token
from storage import save_json, write_private
from triage_activity import (
    RoutingEvidence,
    failure_category,
    log_quota,
    topic_terms,
)

ROOT = Path(__file__).parent
SIGNALS = {
    "cudf.pandas": r"\bcudf\.pandas\b",
    "cudf-polars": r"\bcudf[_-]polars\b",
    "pylibcudf": r"\bpylibcudf\b",
    "Java": r"\bai\.rapids\.cudf\b|\bjava/src/|\bcudf-java\b",
    "Python": r"\b(?:import|from)\s+cudf\b|\bpython/cudf/|\bcudf\.(?:Series|DataFrame|Index|read_\w+)\b",
    "libcudf": r"\bcudf::\w+|\bcpp/(?:src|include|tests)/",
    "CMake": r"CMake Error|CMakeLists\.txt|\bfind_package\s*\(",
}
PYTHON_SPECIALTIES = {"cudf.pandas", "cudf-polars", "pylibcudf"}
NATIVE_REPRODUCTION = re.compile(
    r"(?<!never )(?<!not )\breproduc(?:es|ed|ible)\s+"
    r"(?:directly in `?libcudf`?(?=[.,;]|\s*$)|in `?libcudf`?(?=\s+(?:independently of|without)\b))",
    re.IGNORECASE,
)


SECTION = re.compile(r"(?m)^(?:(#{1,6})[ \t]+(.+)|\*\*(.+?)\*\*[ \t]*)$")
INTENT = re.compile(
    r"describe the bug|describe the problem|related to a problem|describe the solution|expected behavior",
    re.IGNORECASE,
)
DIAGNOSTICS = re.compile(r"^environment (?:overview|details)\b", re.IGNORECASE)
FENCED_BLOCK = re.compile(
    r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", re.M | re.S
)
EXPLICIT_COMPONENTS = {
    "Java": r"\bJava\b",
    "libcudf": r"\blibcudf\b",
}


def match_components(text, component_owners, *, explicit=False):
    matches = {}
    for component, pattern in SIGNALS.items():
        if component not in component_owners:
            continue
        if explicit and component in EXPLICIT_COMPONENTS:
            pattern += "|" + EXPLICIT_COMPONENTS[component]
        if match := re.search(pattern, text):
            matches[component] = match.group()
    if matches.keys() & PYTHON_SPECIALTIES:
        matches.pop("Python", None)
    return matches


def issue_sections(issue):
    # Split headings outside code fences, preserving blocks for fallback evidence.
    body = issue.get("body") or ""
    masked = FENCED_BLOCK.sub(
        lambda match: re.sub(r"[^\n]", " ", match[0]), body
    )
    headings = list(SECTION.finditer(masked))
    opening = body[: headings[0].start()] if headings else body
    intent = [opening]
    supporting = [opening]
    diagnostics_level = None
    for i, heading in enumerate(headings):
        name = heading[2] or heading[3]
        level = len(heading[1]) if heading[1] else 7
        if diagnostics_level is not None and level > diagnostics_level:
            continue
        diagnostics_level = None
        if DIAGNOSTICS.search(name):
            diagnostics_level = level
            continue
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        section = name + body[heading.end() : end]
        supporting.append(section)
        if INTENT.search(name):
            intent.append(section)

    return FENCED_BLOCK.sub("", "\n".join(intent)), "\n".join(supporting)


def classify(issue, component_owners):
    existing = sorted(
        {label["name"] for label in issue["labels"]} & component_owners.keys()
    )
    if existing:
        components = set(existing)
        if (
            len(components) == 2
            and "Python" in components
            and components & PYTHON_SPECIALTIES
        ):
            # A generic Python label adds no routing choice beside one specialty.
            components.remove("Python")
        return sorted(components), {"existing_labels": existing}

    intent, supporting = issue_sections(issue)
    if re.match(r"^\[(?:tracking|story|epic)\]", issue["title"], re.I):
        matches = match_components(
            FENCED_BLOCK.sub("", supporting), component_owners, explicit=True
        )
        if len(matches) > 1:
            return sorted(matches), {
                "matched_signals": matches,
                "signal_source": "tracking issue scope",
            }

    # Higher tiers describe what the reporter wants fixed. Examples, logs, and
    # patches can still help when the report itself doesn't name a component.
    tiers = (
        ("title", issue["title"], True),
        (
            "problem or requested behavior",
            intent,
            True,
        ),
        ("supporting details", supporting, False),
    )
    for source, text, explicit in tiers:
        if matches := match_components(
            text, component_owners, explicit=explicit
        ):
            # A standalone native reproduction identifies the failing layer even
            # when the report also describes symptoms through the Python bindings.
            if (
                source == "problem or requested behavior"
                and matches.keys() == {"libcudf", "pylibcudf"}
                and (native := NATIVE_REPRODUCTION.search(text))
            ):
                return ["libcudf"], {
                    "matched_signals": {"libcudf": native.group()},
                    "signal_source": "standalone libcudf reproduction",
                }
            return sorted(matches), {
                "matched_signals": matches,
                "signal_source": source,
            }
    return [], {"matched_signals": {}}


def linked_pr_references(issue, repository):
    pattern = (
        rf"https://github\.com/{re.escape(repository)}/pull/([1-9][0-9]*)"
        r"(?=$|[/?#\s)>\]\"',.])(?:/changes|/files)?(?:#discussion_r([1-9][0-9]*))?"
    )
    text = issue["title"] + "\n" + (issue.get("body") or "")
    references = {}
    for number, comment in re.findall(pattern, text, re.IGNORECASE):
        if number not in references and len(references) == 3:
            continue
        comments = references.setdefault(number, [])
        if comment and comment not in comments and len(comments) < 3:
            comments.append(comment)
    return references


def eligible_members(team, team_members, author):
    return {
        member["login"].casefold()
        for member in team_members(team)
        if member.get("type") == "User"
        and member["login"].casefold() != author
    }


def cross_component(issue, result, components, owners, team_members, activity):
    result.update(component="Cross-component", components=components)
    if issue.get("assignees"):
        return {**result, "reason": "Issue already has an assignee"}
    eligible = set()
    author = issue["user"]["login"].casefold()
    if activity:
        try:
            for team in sorted({owners[c] for c in components}):
                eligible.update(eligible_members(team, team_members, author))
        except (RuntimeError, TimeoutExpired):
            return {
                **result,
                "reason": "Cross-component coordinator needs confirmation because a codeowner roster was unavailable",
            }
        if coordinator := activity.coordinator(issue, eligible):
            login, issues = coordinator
            return {
                **result,
                "first_contact": login,
                "related_issues": issues,
                "reason": "Suggested coordinator owns multiple linked cuDF issues",
            }
    return {
        **result,
        "reason": "Cross-component work with no clear coordinator in the linked issues",
    }


def propose(
    issue,
    component_owners,
    team_members,
    linked_activity=None,
    routing_evidence=None,
):
    result = {
        "issue": issue["number"],
        "component": None,
        "suggested_label": None,
        "first_contact": None,
    }
    if issue.get("pull_request") is not None or issue["state"] != "open":
        return {**result, "reason": "Only open issues are eligible"}
    components, evidence = classify(issue, component_owners)
    result.update(evidence)
    if issue.get("assignees") and "existing_labels" in evidence:
        result["suppress_dm"] = True
        if len(components) == 1:
            result["component"] = components[0]
        return {
            **result,
            "reason": "Issue already has a component label and an assignee",
        }
    parent = routing_evidence.parent(issue) if routing_evidence else None
    parent_components = classify(parent, component_owners)[0] if parent else []
    if len(parent_components) == 1 and (
        not components or parent_components == components
    ):
        result["parent_issue"] = parent["number"]
        if not components:
            components = parent_components
            result["signal_source"] = "explicit parent issue"

    problem, _ = issue_sections(issue)
    terms = topic_terms(issue["title"], problem)
    if not components and routing_evidence:
        if inferred := routing_evidence.infer_component(
            issue, terms, component_owners
        ):
            component, prs, matched = inferred
            components = [component]
            result.update(
                component_prs=prs,
                matched_signals={component: ", ".join(matched)},
                signal_source="matching work in one component",
            )

    if len(components) > 1 and (
        "existing_labels" in evidence
        or evidence.get("signal_source") == "tracking issue scope"
    ):
        return cross_component(
            issue,
            result,
            components,
            component_owners,
            team_members,
            routing_evidence,
        )
    if len(components) != 1:
        reason = (
            "Conflicting component evidence"
            if components
            else "No strong component evidence"
        )
        return {**result, "reason": reason}

    component = components[0]
    team = component_owners[component]
    result.update(component=component, team=team)
    if "existing_labels" not in result:
        result["suggested_label"] = component
    if issue.get("assignees"):
        return {**result, "reason": "Issue already has an assignee"}

    author = issue["user"]["login"].casefold()
    try:
        eligible = eligible_members(team, team_members, author)
    except (RuntimeError, TimeoutExpired):
        return {**result, "reason": "Unable to read the codeowner team roster"}

    if not eligible:
        return {**result, "reason": "No eligible team member"}
    activity = list(linked_activity(issue)) if linked_activity else []
    # A specific cited discussion is more relevant than general PR participation.
    for role in ("comment author", "author", "reviewer"):
        for number, participants in activity:
            if candidates := set(eligible).intersection(participants[role]):
                result["linked_pr"] = number
                result["linked_role"] = role
                if role == "comment author":
                    eligible = [
                        next(
                            login
                            for login in participants[role]
                            if login in candidates
                        )
                    ]
                    result["linked_comment"] = participants[role][eligible[0]]
                else:
                    eligible = sorted(candidates)
                break
        else:
            continue
        break
    if parent and "parent_issue" in result and "linked_pr" not in result:
        parent_owners = {
            u["login"].casefold() for u in parent.get("assignees", [])
        } & eligible
        if len(parent_owners) == 1:
            return {
                **result,
                "first_contact": parent_owners.pop(),
                "reason": f"Eligible {component} codeowner assigned to parent issue #{parent['number']}",
            }
    unavailable = False
    if "linked_pr" not in result and routing_evidence:
        match, unavailable = routing_evidence.recent_match(
            issue, terms, eligible
        )
        if match:
            terms = ", ".join(match["terms"])
            return {
                **result,
                "first_contact": match["login"],
                "expertise_pr": match["number"],
                "reason": f"Eligible {component} codeowner {match['role']} recent PR #{match['number']} matching {terms}",
            }
    # Spread intake across the team while keeping the same choice on a rerun.
    seed = (
        f"parent:{result['parent_issue']}"
        if "parent_issue" in result
        else issue["html_url"]
    ).encode()
    result["first_contact"] = max(
        eligible,
        key=lambda login: hashlib.sha256(
            seed + b":" + login.encode()
        ).digest(),
    )
    return {
        **result,
        "routing_basis": "linked PR" if "linked_pr" in result else "rotation",
        "reason": (
            f"Eligible {result['linked_role']} on linked PR #{result['linked_pr']}"
            if "linked_pr" in result
            else (
                f"Eligible {component} codeowner selected by rotation; topic lookup was incomplete"
                if unavailable
                else f"Eligible {component} codeowner selected by rotation; no topic-specific match found"
            )
        ),
    }


def apply_triage_duty(issue, proposal, roster, owners, team_members):
    if issue.get("assignees"):
        return {
            **proposal,
            "existing_assignees": [u["login"] for u in issue["assignees"]],
        }
    if issue["state"] != "open" or "pull_request" in issue:
        return proposal
    if (
        proposal["first_contact"]
        and proposal.get("routing_basis") != "rotation"
    ):
        return proposal

    author = issue["user"]["login"].casefold()
    component = proposal.get("component")
    component_duty = roster.get(component, [])
    repo_duty = roster.get("repository", [])
    if not (component_duty or repo_duty):
        return proposal
    components = proposal.get("components", [component])
    teams = {owners[name] for name in components if name in owners}
    try:
        codeowners = {
            login
            for team in sorted(teams)
            for login in eligible_members(team, team_members, author)
        }
    except (RuntimeError, TimeoutExpired):
        return proposal
    for kind, contacts in (
        ("Component triage duty", component_duty),
        ("Repository triage duty", repo_duty),
    ):
        eligible = sorted(
            codeowners & {login.casefold() for login in contacts}
        )
        if eligible:
            # Related issues should share a fallback when they explicitly cite a parent.
            seed = proposal.get("parent_issue", issue["number"])
            index = int(hashlib.sha256(str(seed).encode()).hexdigest(), 16)
            return {
                **proposal,
                "first_contact": eligible[index % len(eligible)],
                "routing_basis": "triage duty",
                "reason": f"{kind}; {fallback_reason(proposal)}",
            }
    return proposal


def fallback_reason(proposal):
    reason = proposal["reason"]
    if "selected by rotation; " in reason:
        return reason.split("; ", 1)[1]
    return reason


def evidence_urls(repository, proposal):
    urls = []
    base = f"https://github.com/{repository}"
    if number := proposal.get("linked_pr"):
        url = f"{base}/pull/{number}"
        if comment := proposal.get("linked_comment"):
            url += f"#discussion_r{comment}"
        urls.append(url)
    for number in [
        proposal.get("expertise_pr"),
        *proposal.get("component_prs", []),
    ]:
        if number:
            urls.append(f"{base}/pull/{number}")
    for number in [
        proposal.get("parent_issue"),
        *proposal.get("related_issues", []),
    ]:
        if number:
            urls.append(f"{base}/issues/{number}")
    return list(dict.fromkeys(urls))


def review_report(repository, proposals):
    lines = [
        "# Issue routing review",
        "",
        f"{len(proposals)} issues replayed at {timestamp()}. Existing assignments are retained.",
        "Record **Agree**, **Reasonable**, **Wrong route**, or **Needs triage** and an alternate contact if needed.",
        "",
        "| Issue | Component | Contact | Why | Evidence | Your verdict / alternate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in proposals:
        number = row["issue"]
        component = (
            ", ".join(row.get("components", []))
            or row["component"]
            or "Unclassified"
        )
        contact = (
            row["first_contact"]
            or ", ".join(row.get("existing_assignees", []))
            or "—"
        )
        evidence = ", ".join(
            f"[{url.split('/', 4)[4]}]({url})"
            for url in evidence_urls(repository, row)
        )
        issue = f"[#{number}](https://github.com/{repository}/issues/{number}) {escape(row['title'])}"
        reason = row["reason"]
        if source := row.get("signal_source"):
            evidence = ", ".join(filter(None, [evidence, escape(source)]))
        if row.get("suppress_dm"):
            reason += " (DM skipped)"
        lines.append(
            f"| {issue} | {escape(component)} | {escape(contact)} | {escape(reason)} | {evidence} | |"
        )
    return "\n".join(lines) + "\n"


def opened_issue_number(event, repository):
    if (
        event.get("action") != "opened"
        or event.get("repository", {}).get("full_name") != repository
        or "issue" not in event
    ):
        raise ValueError(
            "Expected an issue opened event for the configured repository"
        )
    number = event["issue"]["number"]
    validate_numbers([number])
    return number


def dm_payload(config, proposal):
    component = proposal["component"] or "Manual triage"
    label = proposal["suggested_label"] or "None"
    contact = proposal["first_contact"] or "None"
    url = (
        f"https://github.com/{config['repository']}/issues/{proposal['issue']}"
    )
    lines = [
        "Issue triage preview · no action requested",
        url,
        f"Suggested first contact: {contact}",
        f"Why: {proposal['reason']}",
        f"Component: {component}",
        f"Proposed label: {label}",
    ]
    if components := proposal.get("components"):
        lines.append("Components involved: " + ", ".join(components))
    if not proposal["first_contact"] and "assignee" not in proposal["reason"]:
        lines.append(
            f"Routing decision: {config['primary_contact']} to confirm the first contact"
        )
    lines.extend(evidence_urls(config["repository"], proposal))
    if labels := proposal.get("existing_labels"):
        lines.append("Existing component labels: " + ", ".join(labels))
    if source := proposal.get("signal_source"):
        lines.append(f"Evidence source: {source}")
    for name, signal in proposal.get("matched_signals", {}).items():
        lines.append(f"Evidence for {name}: {' '.join(signal.split())}")
    # Issue text and contact names must never turn into Slack mentions.
    return {
        **payload(recipient(config), "\n".join(lines)),
        "mrkdwn": False,
        "link_names": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--numbers", nargs="+", type=int)
    mode.add_argument("--diagnostics", action="store_true")
    parser.add_argument(
        "--probe-issue",
        type=int,
        help="Optionally replay one issue in diagnostics mode",
    )
    mode.add_argument(
        "--event",
        type=Path,
        help="Send a DM preview for an issues.opened event",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--review-report",
        type=Path,
        help="Write a Markdown decision review table",
    )
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text())
    repository = config["repository"]
    if args.probe_issue is not None and not args.diagnostics:
        parser.error("--probe-issue requires --diagnostics")
    github = GitHub()
    search_token = os.environ.get("TRIAGE_SEARCH_TOKEN")
    search_github = GitHub(token=search_token) if search_token else github
    if args.diagnostics:
        if args.output or args.review_report:
            parser.error(
                "--diagnostics only prints quota and failure categories"
            )
        if args.probe_issue is not None and args.probe_issue < 1:
            parser.error("--probe-issue must be a positive issue number")
        core_quota_available = log_quota(github, search_github=search_github)
        if args.probe_issue is None:
            if not core_quota_available:
                raise SystemExit(1)
            return
        numbers = [args.probe_issue]
    elif args.event:
        event = json.loads(args.event.read_text())
        try:
            numbers = [opened_issue_number(event, repository)]
        except ValueError as error:
            parser.error(str(error))
        if args.output or args.review_report:
            parser.error("--output and --review-report are for local previews")
    else:
        if not args.output:
            parser.error("--numbers requires --output")
        numbers = args.numbers
        try:
            validate_numbers(numbers)
        except ValueError as error:
            parser.error(str(error))

    policy = json.loads((ROOT / "policy.json").read_text())
    owners = policy["component_owners"]
    rosters = {}

    def team_members(team):
        if team not in rosters:
            org, slug = team.split("/", 1)
            rosters[team] = github.get(
                f"orgs/{org}/teams/{slug}/members?per_page=100",
                paginate=True,
                timeout=30,
            )
        return rosters[team]

    def linked_activity(issue):
        for number, comments in linked_pr_references(
            issue, repository
        ).items():
            endpoint = f"repos/{repository}/pulls/{number}"
            comment_authors = {}
            participants = {
                "comment author": comment_authors,
                "author": set(),
                "reviewer": set(),
            }
            for comment_id in comments:
                try:
                    comment = github.get(
                        f"repos/{repository}/pulls/comments/{comment_id}",
                        timeout=10,
                    )
                except (RuntimeError, TimeoutExpired):
                    continue
                # The repository-wide comment endpoint can return a different PR's comment.
                if comment.get(
                    "pull_request_url"
                ) == f"https://api.github.com/{endpoint}" and (
                    user := comment.get("user")
                ):
                    comment_authors.setdefault(
                        user["login"].casefold(), comment_id
                    )
            try:
                pr = github.get(endpoint, timeout=10)
                if user := pr.get("user"):
                    participants["author"].add(user["login"].casefold())
                reviews = github.get(
                    f"{endpoint}/reviews?per_page=100",
                    paginate=True,
                    timeout=10,
                )
            except (RuntimeError, TimeoutExpired):
                # Rotation remains available if GitHub cannot supply PR evidence.
                reviews = []
            for review in reviews:
                if review["state"] in {
                    "APPROVED",
                    "CHANGES_REQUESTED",
                    "COMMENTED",
                } and (user := review.get("user")):
                    participants["reviewer"].add(user["login"].casefold())
            yield number, participants

    routing_evidence = RoutingEvidence(
        github, repository, search_github=search_github
    )
    proposals = []
    for number in numbers:
        try:
            issue = github.get(
                f"repos/{repository}/issues/{number}", timeout=30
            )
        except (RuntimeError, TimeoutExpired, json.JSONDecodeError) as error:
            if not args.diagnostics:
                raise
            print(json.dumps({"triage_probe_error": failure_category(error)}))
            raise SystemExit(1) from None
        if args.event and (
            issue["state"] != "open" or "pull_request" in issue
        ):
            return
        proposal = propose(
            issue, owners, team_members, linked_activity, routing_evidence
        )
        proposal = apply_triage_duty(
            issue,
            proposal,
            policy.get("triage_duty", {}),
            owners,
            team_members,
        )
        proposals.append({**proposal, "title": issue.get("title", "")})
    if args.diagnostics or (args.event and routing_evidence.failures):
        routing_evidence.log_diagnostics()
        log_quota(github, search_github=search_github)
    if args.diagnostics:
        return
    if args.event:
        if not proposals[0].get("suppress_dm"):
            post(
                slack_token(allow_prompt=False),
                dm_payload(config, proposals[0]),
            )
    else:
        save_json(args.output, proposals)
        if args.review_report:
            write_private(
                args.review_report, review_report(repository, proposals)
            )


if __name__ == "__main__":
    main()
