# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded GitHub evidence for issue routing suggestions."""

import json
import re
from collections import Counter
from datetime import timedelta
from subprocess import TimeoutExpired
from urllib.parse import urlencode

from report import parse_time

IDENTIFIER = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z]\w*|[a-z]+[A-Z]\w*|[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b"
)
# Package and container names are too broad to establish topic expertise.
GENERIC = {
    "cudf",
    "cudf_polars",
    "pylibcudf",
    "cupy",
    "numpy",
    "pandas",
    "pyarrow",
    "polars",
    "dataframe",
    "series",
    "readme_md",
    "pytest_mark",
    "import_cudf",
}


def topic_terms(title, problem):
    # Preserve title priority and token boundaries so e.g. getData cannot match getDataSize.
    return list(
        dict.fromkeys(
            term.casefold()
            for term in IDENTIFIER.findall(title + "\n" + problem)
            if term.casefold() not in GENERIC
        )
    )[:8]


def component_for_path(path):
    for prefix, component in (
        ("python/cudf/cudf/pandas/", "cudf.pandas"),
        ("python/cudf_polars/", "cudf-polars"),
        ("python/pylibcudf/", "pylibcudf"),
        ("python/cudf/", "Python"),
        ("java/", "Java"),
        ("cpp/", "libcudf"),
    ):
        if path.startswith(prefix):
            return component
    return None


def failure_category(error):
    # GitHub CLI error text can include a query or response. Only emit fixed categories.
    if isinstance(error, TimeoutExpired):
        return "timeout"
    if isinstance(error, json.JSONDecodeError):
        return "invalid_json"
    message = str(error).casefold()
    if "secondary rate limit" in message or "abuse detection" in message:
        return "secondary_rate_limit"
    if "api rate limit exceeded" in message:
        return "primary_rate_limit"
    if "rate limit" in message or "http 429" in message:
        return "rate_limited"
    for status in (401, 403, 404, 422):
        if f"http {status}" in message:
            return f"http_{status}"
    if re.search(r"\bhttp 5[0-9]{2}\b", message):
        return "http_5xx"
    return "api_error"


def log_quota(github, *, search_github=None):
    if search_github is None or search_github is github:
        sources = [("default", github, ("core", "search"))]
    else:
        sources = [
            ("project", github, ("core",)),
            ("workflow", search_github, ("search",)),
        ]

    quota = {}
    for credential, client, buckets in sources:
        try:
            resources = client.get("rate_limit", timeout=10)["resources"]
            for bucket in buckets:
                quota[bucket] = {
                    field: int(resources[bucket][field])
                    for field in ("limit", "remaining", "used", "reset")
                }
        except (
            KeyError,
            TypeError,
            ValueError,
            RuntimeError,
            TimeoutExpired,
        ) as error:
            print(
                json.dumps(
                    {
                        "triage_quota_error": failure_category(error),
                        "credential": credential,
                    }
                )
            )
    if quota:
        print(json.dumps({"triage_quota": quota}))
    return "core" in quota


class RoutingEvidence:
    def __init__(self, github, repository, *, search_github=None):
        self.github = github
        # The Project credential can read rosters but GitHub rejects its repo-scoped searches.
        self.search_github = (
            search_github if search_github is not None else github
        )
        self.repository = repository
        self.root = f"repos/{repository}"
        self.cache = {}
        self.attempts = Counter()
        self.failures = Counter()

    def get(self, endpoint, stage):
        if endpoint not in self.cache:
            self.attempts[stage] += 1
            github = self.search_github if stage == "search" else self.github
            try:
                self.cache[endpoint] = github.get(endpoint, timeout=6)
            except (
                RuntimeError,
                TimeoutExpired,
                json.JSONDecodeError,
            ) as error:
                self.failures[stage, failure_category(error)] += 1
                self.cache[endpoint] = None
            else:
                if stage == "search" and self.cache[endpoint].get(
                    "incomplete_results"
                ):
                    self.failures[stage, "incomplete_results"] += 1
        return self.cache[endpoint]

    def log_diagnostics(self):
        print(
            json.dumps(
                {"triage_lookup_attempts": dict(self.attempts)}, sort_keys=True
            )
        )
        for (stage, category), count in sorted(self.failures.items()):
            print(
                json.dumps(
                    {
                        "triage_lookup": stage,
                        "category": category,
                        "count": count,
                    }
                )
            )

    def recent_work(self, issue, terms):
        if not terms:
            return [], False
        opened = parse_time(issue["created_at"])
        since = opened - timedelta(days=180)
        found = {}
        unavailable = False
        for term in terms[:2]:
            query = urlencode(
                {
                    "q": f'repo:{self.repository} is:pr is:merged merged:{since.date()}..{opened.date()} "{term}" in:title,body',
                    "sort": "updated",
                    "per_page": 8,
                }
            )
            response = self.get(f"search/issues?{query}", "search")
            if response is None or response.get("incomplete_results"):
                unavailable = True
                continue
            found.update((pr["number"], pr) for pr in response["items"])

        def matches(text):
            return set(terms) & set(re.findall(r"[a-z0-9_]+", text.casefold()))

        candidates = []
        for pr in found.values():
            title = matches(pr["title"])
            body = matches(pr.get("body") or "")
            if title or body:
                candidates.append((pr, title, body))
        candidates.sort(
            key=lambda entry: (
                len(entry[1]),
                len(entry[2]),
                entry[0]["updated_at"],
                entry[0]["number"],
            ),
            reverse=True,
        )
        work = []
        for pr, title, body in candidates[:4]:
            endpoint = f"{self.root}/pulls/{pr['number']}"
            details = self.get(endpoint, "pr_details")
            if details is None:
                unavailable = True
                continue
            merged_at = details.get("merged_at")
            if not merged_at:
                continue
            merged = parse_time(merged_at)
            if not since <= merged <= opened:
                continue
            paths = self.get(f"{endpoint}/files?per_page=30", "changed_files")
            unavailable |= paths is None
            path = matches(" ".join(file["filename"] for file in paths or []))
            terms_matched = title | body | path
            # A single body-only mention is weak evidence, especially in copied logs.
            if not (title or path or len(terms_matched) >= 2):
                continue
            work.append(
                (
                    pr["number"],
                    details,
                    merged,
                    paths or [],
                    terms_matched,
                    len(title) * 3 + len(path) * 2 + len(body),
                )
            )
        return work, unavailable

    def infer_component(self, issue, terms, supported):
        work, unavailable = self.recent_work(issue, terms)
        evidence = {}
        for number, details, _, files, matched, score in work:
            if score < 3 or details.get("changed_files") != len(files):
                continue
            components = {
                component_for_path(row["filename"]) for row in files
            } - {None}
            if len(components) == 1:
                component = components.pop()
                if component in supported:
                    evidence.setdefault(component, []).append(
                        (number, matched)
                    )
        if unavailable or len(evidence) != 1:
            return None
        component, support = next(iter(evidence.items()))
        if len(support) < 2:
            return None
        return (
            component,
            [number for number, _ in support],
            sorted(set().union(*(terms for _, terms in support))),
        )

    def recent_match(self, issue, terms, eligible):
        work, unavailable = self.recent_work(issue, terms)
        if not work:
            return None, unavailable
        opened = parse_time(issue["created_at"])
        best = None
        for number, details, merged, _, terms_matched, strength in work:
            reviews = self.get(
                f"{self.root}/pulls/{number}/reviews?per_page=100", "reviews"
            )
            unavailable |= reviews is None
            author = (details.get("user") or {}).get("login", "").casefold()
            reviewers = {
                (review.get("user") or {}).get("login", "").casefold()
                for review in reviews or []
                if review["state"] in {"APPROVED", "CHANGES_REQUESTED"}
                and review.get("submitted_at")
                and parse_time(review["submitted_at"]) <= opened
            }
            for login in sorted(eligible & (reviewers | {author})):
                role = "authored" if login == author else "reviewed"
                score = (
                    strength,
                    role == "authored",
                    merged,
                )
                if best is None or score > best[0]:
                    best = (
                        score,
                        {
                            "login": login,
                            "number": number,
                            "role": role,
                            "terms": sorted(terms_matched),
                        },
                    )
        return (best[1] if best else None), unavailable

    def native_implementation_path(self, number):
        files = self.get(
            f"{self.root}/pulls/{number}/files?per_page=30", "changed_files"
        )
        # A truncated file list cannot rule out changes in another component.
        if not files or len(files) >= 30:
            return None
        paths = [
            file["filename"]
            for file in files
            if not set(file["filename"].split("/")) & {"test", "tests"}
        ]
        if paths and all(
            path.startswith(("cpp/src/", "cpp/include/")) for path in paths
        ):
            return paths[0]
        return None

    def parent(self, issue):
        text = issue.get("body") or ""
        pattern = rf"(?im)^\s*(?:part of|sub[- ]?issue of|parent:?)\s+(?:https://github\.com/{re.escape(self.repository)}/issues/|#)([1-9][0-9]*)\b"
        numbers = set(re.findall(pattern, text))
        if len(numbers) != 1:
            return None
        number = int(numbers.pop())
        if number == issue["number"]:
            return None
        related = self.get(f"{self.root}/issues/{number}", "parent_issue")
        return related if related and "pull_request" not in related else None

    def coordinator(self, issue, eligible):
        # Only explicit cuDF references count; external work cannot establish a cuDF owner.
        text = issue.get("body") or ""
        pattern = rf"https://github\.com/{re.escape(self.repository)}/issues/(\d+)\b|(?<![\w/#])#(\d+)\b"
        numbers = list(
            dict.fromkeys(
                int(full or short)
                for full, short in re.findall(pattern, text, re.I)
            )
        )
        by_owner = {}
        for number in [n for n in numbers if n != issue["number"]][:5]:
            related = self.get(f"{self.root}/issues/{number}", "related_issue")
            if not related or "pull_request" in related:
                continue
            for assignee in related.get("assignees", []):
                login = assignee["login"].casefold()
                if login in eligible:
                    by_owner.setdefault(login, set()).add(number)
        ranked = sorted(by_owner.items(), key=lambda row: -len(row[1]))
        if (
            ranked
            and len(ranked[0][1]) >= 2
            and (len(ranked) == 1 or len(ranked[0][1]) > len(ranked[1][1]))
        ):
            login, related = ranked[0]
            return login, sorted(related)
        return None
