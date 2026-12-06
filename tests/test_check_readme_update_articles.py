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
