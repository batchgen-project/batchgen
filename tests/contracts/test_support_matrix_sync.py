"""Anti-drift contract pinning docs/support-matrix.md to runtime_preflight.py.

GPU architecture (SM) support varies by exact model_type. This contract test
verifies that the 'GPU Architecture (SM) & Capability Matrix' table in
docs/support-matrix.md stays in 1-to-1 sync with the runtime contracts in
batchgen/runtime/runtime_preflight.py and that all local doc links resolve.
"""

from __future__ import annotations

import re
from pathlib import Path

from batchgen.runtime import runtime_preflight as rp

REPO = Path(__file__).resolve().parents[2]
SUPPORT_MATRIX_PATH = REPO / "docs" / "support-matrix.md"
SM_SECTION_HEADER = "## GPU Architecture (SM) & Capability Matrix"
CONTRACT_STATUSES = {"Supported", "Experimental", "Contract-only"}
SM_COLUMNS = {
    "SM90 / SM90a (Hopper)": (9, 0),
    "SM100": (10, 0),
    "SM103": (10, 3),
    "SM120": (12, 0),
}
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")


def _parse_sm_matrix_rows() -> list[dict[str, str]]:
    text = SUPPORT_MATRIX_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    try:
        start = next(
            i for i, line in enumerate(lines) if line.strip() == SM_SECTION_HEADER
        )
    except StopIteration as exc:
        raise AssertionError(
            f"{SUPPORT_MATRIX_PATH.relative_to(REPO)} is missing section "
            f"{SM_SECTION_HEADER!r}"
        ) from exc

    section_lines: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        section_lines.append(line)

    table_lines = [line.strip() for line in section_lines if line.strip().startswith("|")]
    assert len(table_lines) >= 3, (
        f"Expected a Markdown table under {SM_SECTION_HEADER!r} in "
        f"{SUPPORT_MATRIX_PATH.relative_to(REPO)}"
    )

    headers = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
    rows: list[dict[str, str]] = []
    for row_line in table_lines[2:]:
        cells = [cell.strip() for cell in row_line.strip("|").split("|")]
        assert len(cells) == len(headers), (
            f"Malformed SM matrix row (expected {len(headers)} cells, got "
            f"{len(cells)}): {row_line}"
        )
        rows.append(dict(zip(headers, cells)))
    return rows


def _extract_model_type(cell: str) -> str:
    match = re.fullmatch(r"`([^`]+)`", cell.strip())
    assert match is not None, (
        f"Model type cell must be backtick-wrapped exact key, got {cell!r}"
    )
    return match.group(1)


def test_sm_matrix_covers_all_registered_model_types():
    rows = _parse_sm_matrix_rows()
    documented_list = [_extract_model_type(row["Model type"]) for row in rows]
    duplicates = sorted(
        m for m in set(documented_list) if documented_list.count(m) > 1
    )
    assert not duplicates, f"Duplicate model_type rows in SM matrix: {duplicates}"

    documented = set(documented_list)
    registered = set(rp._CONTRACTS.keys())
    missing = sorted(registered - documented)
    extra = sorted(documented - registered)
    assert not missing and not extra, (
        "docs/support-matrix.md SM matrix drifted from "
        "batchgen/runtime/runtime_preflight.py::_CONTRACTS — "
        f"missing={missing}, extra={extra}"
    )


def test_sm_matrix_matches_runtime_preflight_capabilities():
    rows = _parse_sm_matrix_rows()
    mismatches: list[str] = []
    for row in rows:
        model_type = _extract_model_type(row["Model type"])
        for column, capability in SM_COLUMNS.items():
            try:
                selected = rp._contract_for_capability(model_type, capability)
            except rp.RuntimePreflightError:
                expected = {"Unsupported (fail-fast)"}
            else:
                # SM10x can select the base contract without a dedicated backend.
                if capability[0] == 10 and model_type not in rp._BLACKWELL_CONTRACTS:
                    assert selected is rp._CONTRACTS[model_type]
                    expected = {"Default"}
                else:
                    expected = CONTRACT_STATUSES
            if row[column] not in expected:
                mismatches.append(
                    f"{model_type} [{column}]: got {row[column]!r}, "
                    f"expected one of {sorted(expected)}"
                )

    assert not mismatches, (
        "docs/support-matrix.md SM matrix disagrees with runtime_preflight.py:\n  "
        + "\n  ".join(mismatches)
    )


def test_support_matrix_local_doc_links_exist():
    text = SUPPORT_MATRIX_PATH.read_text(encoding="utf-8")
    missing: list[str] = []
    for url in MD_LINK_RE.findall(text):
        if url.startswith(("http://", "https://", "#")):
            continue
        rel = url.split("#", 1)[0]
        if not rel:
            continue
        target = (SUPPORT_MATRIX_PATH.parent / rel).resolve()
        if not target.exists():
            missing.append(url)
    assert not missing, (
        f"docs/support-matrix.md has broken local link(s): {missing}"
    )
