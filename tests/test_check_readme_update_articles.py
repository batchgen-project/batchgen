"""Unit tests for release-article validation in scripts/check_readme_update.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_checker():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "check_readme_update", root / "scripts" / "check_readme_update.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_linked_articles_passes_with_performance_and_deployment(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    article = tmp_path / "docs" / "articles" / "2026-12-demo.md"
    article.parent.mkdir(parents=True)
    article.write_text(
        "# Demo Model\n\n## Performance Results\n1.5x faster.\n\n## Deployment Guideline\nRun server.\n",
        encoding="utf-8",
    )
    lines = ["- **2026/12 — Demo.** See [article](docs/articles/2026-12-demo.md)."]
    assert mod.verify_linked_articles(readme, lines) == 1


def test_verify_linked_articles_fails_on_missing_article(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    lines = ["- **2026/12 — Demo.** See [article](docs/articles/2026-12-missing.md)."]
    with pytest.raises(SystemExit, match="missing release article"):
        mod.verify_linked_articles(readme, lines)


def test_verify_linked_articles_fails_without_deployment_section(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    article = tmp_path / "docs" / "articles" / "2026-12-nodeploy.md"
    article.parent.mkdir(parents=True)
    article.write_text(
        "# Demo Model\n\n## Performance Results\n1.5x faster.\n",
        encoding="utf-8",
    )
    lines = ["- **2026/12 — Demo.** See [article](docs/articles/2026-12-nodeploy.md)."]
    with pytest.raises(SystemExit, match="Deploy"):
        mod.verify_linked_articles(readme, lines)


def test_verify_news_entries_passes_concise_2_to_3_lines_with_doc_link(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    guide = tmp_path / "docs" / "deploy-demo.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("# Demo\n", encoding="utf-8")
    lines = [
        "<!-- news-rewrite-ack 2026/12: test -->",
        "- **2026/12 — Demo model support.**",
        "  Adds 4x8 serving support with prefix caching and CUDA graphs.",
        "  See the [deployment guide](docs/deploy-demo.md).",
        "- **2026/01 — BatchGen v1.0** released.",
    ]
    assert mod.verify_news_entries(readme, lines) == 2


def test_verify_news_entries_fails_over_3_lines(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    guide = tmp_path / "docs" / "deploy-demo.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("# Demo\n", encoding="utf-8")
    lines = [
        "- **2026/12 — Demo model support.**",
        "  Line two.",
        "  Line three.",
        "  Line four with [guide](docs/deploy-demo.md).",
    ]
    with pytest.raises(SystemExit, match="max 3"):
        mod.verify_news_entries(readme, lines)


def test_verify_news_entries_fails_over_visible_char_limit(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    guide = tmp_path / "docs" / "deploy-demo.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("# Demo\n", encoding="utf-8")
    lines = [
        "- **2026/12 — Demo.** " + ("word " * 70) + "[guide](docs/deploy-demo.md).",
    ]
    with pytest.raises(SystemExit, match="visible chars"):
        mod.verify_news_entries(readme, lines)


def test_verify_news_entries_fails_recent_entry_without_doc_link(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    lines = ["- **2026/12 — Demo.** Adds demo model serving without any link."]
    with pytest.raises(SystemExit, match="at least one doc/article link"):
        mod.verify_news_entries(readme, lines)


def test_verify_news_entries_fails_broken_local_link(tmp_path):
    mod = _load_checker()
    readme = tmp_path / "README.md"
    lines = ["- **2026/12 — Demo.** See [missing](docs/does-not-exist.md)."]
    with pytest.raises(SystemExit, match="missing local path"):
        mod.verify_news_entries(readme, lines)
