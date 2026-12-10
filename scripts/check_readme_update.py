#!/usr/bin/env python3
"""Check that README News updates preserve history and newest-first order."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


DATE_RE = re.compile(r"(?<!\d)(20\d{2}/(?:0[1-9]|1[0-2]))(?!\d)")
ARTICLE_LINK_RE = re.compile(r"\((docs/articles/[^)\s]+\.md)\)")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
COMMENT_RE = re.compile(r"^\s*<!--.*-->\s*$")

MAX_NEWS_ENTRY_LINES = 3
MAX_NEWS_ENTRY_VISIBLE_CHARS = 320
DOC_LINK_REQUIRED_SINCE = "2026/09"


def parse_news_entries(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Group non-comment News lines into (YYYY/MM date, bullet lines) entries."""
    entries: list[tuple[str, list[str]]] = []
    for line in lines:
        if COMMENT_RE.match(line):
            continue
        if line.lstrip().startswith("-"):
            match = DATE_RE.search(line)
            if not match:
                raise ValueError(f"News bullet has no YYYY/MM date: {line}")
            entries.append((match.group(1), [line]))
        elif entries:
            entries[-1][1].append(line)
    return entries


def _visible_text(entry_lines: list[str]) -> str:
    joined = " ".join(line.strip() for line in entry_lines)
    # Strip markdown link URLs so long paths/URLs do not penalize brevity.
    return MD_LINK_RE.sub(r"\1", joined)


def verify_news_entries(readme_path: Path, lines: list[str]) -> int:
    """Enforce concise 2-3 line News entries with valid doc links."""
    repo_root = readme_path.resolve().parent
    entries = parse_news_entries(lines)
    for date, entry_lines in entries:
        if len(entry_lines) > MAX_NEWS_ENTRY_LINES:
            raise SystemExit(
                f"README News entry ({date}) has {len(entry_lines)} lines "
                f"(max {MAX_NEWS_ENTRY_LINES}); keep News to 2-3 concise lines "
                f"and move details to linked docs:\n  " + "\n  ".join(entry_lines)
            )
        visible = _visible_text(entry_lines)
        if len(visible) > MAX_NEWS_ENTRY_VISIBLE_CHARS:
            raise SystemExit(
                f"README News entry ({date}) has {len(visible)} visible chars "
                f"(max {MAX_NEWS_ENTRY_VISIBLE_CHARS}); keep News to 2-3 concise "
                f"lines and link to docs:\n  " + "\n  ".join(entry_lines)
            )
        links = [url for _, url in MD_LINK_RE.findall("\n".join(entry_lines))]
        if date >= DOC_LINK_REQUIRED_SINCE and not links:
            raise SystemExit(
                f"README News entry ({date}) must include at least one doc/article link:\n  "
                + "\n  ".join(entry_lines)
            )
        for url in links:
            if url.startswith(("http://", "https://", "#")):
                continue
            target = (repo_root / url.split("#", 1)[0]).resolve()
            if not target.exists():
                raise SystemExit(
                    f"README News entry ({date}) links to missing local path: {url}"
                )
    return len(entries)


def verify_linked_articles(readme_path: Path, lines: list[str]) -> int:
    """Ensure every docs/articles/*.md link in News exists and carries Performance + Deployment sections."""
    repo_root = readme_path.resolve().parent
    seen: list[str] = []
    for line in lines:
        for rel in ARTICLE_LINK_RE.findall(line):
            if rel not in seen:
                seen.append(rel)
    for rel in seen:
        article = repo_root / rel
        if not article.is_file():
            raise SystemExit(f"README News links to missing release article: {rel}")
        text = article.read_text(encoding="utf-8")
        lower = text.lower()
        if not re.search(r"(?m)^##\s+.*performance", lower):
            raise SystemExit(
                f"Release article {rel} is missing a '## ... Performance ...' section"
            )
        if not re.search(r"(?m)^##\s+.*deploy", lower):
            raise SystemExit(
                f"Release article {rel} is missing a '## ... Deploy...' section"
            )
    return len(seen)


def news_lines(text: str) -> list[str]:
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "## News")
    except StopIteration as exc:
        raise ValueError("README is missing a '## News' section") from exc

    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            end = i
            break
    entries = [line.rstrip() for line in lines[start + 1 : end] if line.strip()]
    if not entries:
        raise ValueError("README News section is empty")
    if not any(line.lstrip().startswith("-") for line in entries):
        raise ValueError("README News section has no bullet entries")
    return entries


def entry_dates(lines: list[str]) -> list[str]:
    dates = []
    for line in lines:
        if not line.lstrip().startswith("-"):
            continue
        match = DATE_RE.search(line)
        if not match:
            raise ValueError(f"News bullet has no YYYY/MM date: {line}")
        dates.append(match.group(1))
    return dates


def git_text(ref: str, path: str) -> str:
    try:
        return subprocess.check_output(["git", "show", f"{ref}:{path}"], text=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot read {path} at git ref {ref}") from exc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--base-ref", help="Git ref whose News history must be retained")
    args = parser.parse_args()

    missing: list[str] = []
    current = Path(args.readme).read_text()
    current_lines = news_lines(current)
    dates = entry_dates(current_lines)
    if dates != sorted(dates, reverse=True):
        raise SystemExit(f"News dates must be newest-first: {dates}")

    if args.base_ref:
        previous_lines = news_lines(git_text(args.base_ref, args.readme))
        missing = []
        position = 0
        for line in previous_lines:
            try:
                position = current_lines.index(line, position) + 1
            except ValueError:
                missing.append(line)
        if missing:
            # A deliberate rewrite (for example consolidating entries) must
            # leave a fresh acknowledgement comment in the News section, so
            # the rewrite is visible in the diff and cannot happen silently.
            ack = re.compile(r"<!--\s*news-rewrite-ack\s+\d{4}/\d{2}:.+-->")
            new_acks = [
                line for line in current_lines
                if ack.search(line) and line not in previous_lines
            ]
            if not new_acks:
                raise SystemExit(
                    "README News dropped or changed a historical line; "
                    "prepend the new item and preserve existing bullets, or "
                    "record a deliberate rewrite with a NEW comment line "
                    "'<!-- news-rewrite-ack YYYY/MM: reason -->' in the News "
                    "section. Dropped or changed lines:\n  "
                    + "\n  ".join(missing)
                )
            print(
                f"README News rewrite acknowledged by {new_acks[0].strip()}; "
                f"{len(missing)} historical line(s) rewritten"
            )

    verify_news_entries(Path(args.readme), current_lines)
    linked_articles = verify_linked_articles(Path(args.readme), current_lines)
    print(f"README News OK: {len(dates)} entries, newest-first ({linked_articles} linked article(s) verified)")
    if args.base_ref and not missing:
        print(f"README News history preserved from {args.base_ref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
