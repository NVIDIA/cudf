# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded GitHub evidence for issue routing suggestions."""

import re
from datetime import timedelta
from subprocess import TimeoutExpired
from urllib.parse import urlencode

from report import parse_time

IDENTIFIER = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z]\w*|[a-z]+[A-Z]\w*|[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b"
)
# Package names and ubiquitous container types identify the component, not expertise.
GENERIC = {
    "cudf",
    "cudf_polars",
    "pylibcudf",
    "cupy",
    "numpy",
    "pandas",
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


class RoutingEvidence:
    def __init__(self, github, repository):
        self.github = github
        self.repository = repository
        self.root = f"repos/{repository}"
        self.cache = {}

    def get(self, endpoint):
        if endpoint not in self.cache:
            try:
                self.cache[endpoint] = self.github.get(endpoint, timeout=6)
            except (RuntimeError, TimeoutExpired):
                self.cache[endpoint] = None
        return self.cache[endpoint]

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
            response = self.get(f"search/issues?{query}")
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
            details = self.get(endpoint)
            if details is None:
                unavailable = True
                continue
            merged_at = details.get("merged_at")
            if not merged_at:
                continue
            merged = parse_time(merged_at)
            if not since <= merged <= opened:
                continue
            paths = self.get(f"{endpoint}/files?per_page=30")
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
                f"{self.root}/pulls/{number}/reviews?per_page=100"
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

    def parent(self, issue):
        text = issue.get("body") or ""
        pattern = rf"(?im)^\s*(?:part of|sub[- ]?issue of|parent:?)\s+(?:https://github\.com/{re.escape(self.repository)}/issues/|#)([1-9][0-9]*)\b"
        numbers = set(re.findall(pattern, text))
        if len(numbers) != 1:
            return None
        number = int(numbers.pop())
        if number == issue["number"]:
            return None
        related = self.get(f"{self.root}/issues/{number}")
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
            related = self.get(f"{self.root}/issues/{number}")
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
