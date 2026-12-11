"""Stage 9: close-out.

Question: does the pipeline rebuild identically, does every number it uses have a rule or a
source, and is every open limit listed?

1. Manifest: the SHA-256 of every file the pipeline writes (``data/interim``,
   ``data/processed``, ``data/synthetic``, ``models``, ``reports``), saved as
   ``reports/metrics/rebuild/<label>.json``. Take one after each full run of the pipeline
   (``make pipeline``).
2. Rebuild: two manifests compared file by file.
3. Inputs: the input register (``config/input_register.yaml``) against the configuration, as
   ``tests/test_input_register.py`` checks it.
4. Open items, read from ``docs/BUILD_RECORD.md``: every warning still open, the choices that
   await confirmation, the open questions and the charter.

Writes ``reports/stages/09_close_out.md``.

Usage (from the repository root):
    python scripts/close_out.py --manifest run1                  # after the first full run
    python scripts/close_out.py --manifest run2 --compare run1 run2
    python scripts/close_out.py --compare run1 run2              # the report only
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from creditiq.cli import base_parser, config_from_args, require_file
from creditiq.config import find_project_root
from creditiq.reporting.markdown import DISCLAIMER, md_table

logger = logging.getLogger("close_out")

OUTPUT_AREAS = ("data/interim", "data/processed", "data/synthetic", "models", "reports")
MANIFEST_DIR = "reports/metrics/rebuild"
REPORT = "reports/stages/09_close_out.md"
# Files that a run writes but that are expected to differ between runs, with the reason.
# Files that record when or how long a fit ran, named before any comparison was made.
_TRAINED = "the original model's metadata, which records its training time"
_FIT_TIME = "the fit time of each model"
EXPECTED_TO_DIFFER = {
    "models/survival/hazard_models.joblib": "each hazard model stores its own fit time "
    "(Build Record, section 7, Stage 4)",
    "models/pd_models/default_12m.joblib": f"each Stage 2 model stores {_FIT_TIME}",
    "models/pd_models/default_36m.joblib": f"each Stage 2 model stores {_FIT_TIME}",
    **{
        f"models/{fs}/{name}.joblib": f"the bundle carries {_TRAINED}"
        for fs in ("applicant", "origination")
        for name in ("dummy", "logistic_regression", "lightgbm")
    },
    **{
        f"models/{fs}/metadata.json": f"the training time and {_FIT_TIME}"
        for fs in ("applicant", "origination")
    },
    **{
        f"models/{fs}/validation_metrics.csv": f"a column holds {_FIT_TIME}"
        for fs in ("applicant", "origination")
    },
    "reports/evaluation_summary.md": f"a table shows {_FIT_TIME}, and the header the date "
    "on which the summary was written",
    "reports/model_card.md": "the card gives the training time",
    "reports/data_dictionary.md": "the header gives the date on which the dictionary was written",
    # Not named before the first comparison: found when the first full run was compared with
    # the outputs of the stages' own runs (Build Record, Stage 9 tests).
    "models/synth/twin_generator.joblib": "the generator holds the Stage 4 hazard model, "
    "which stores its own fit time (found in the first full rebuild, not named before it)",
}


# --- manifest and rebuild --------------------------------------------------------------------


def take_manifest(root: Path) -> dict[str, dict[str, Any]]:
    """SHA-256 and size of every file in the output areas, by path from the root."""
    skip = {MANIFEST_DIR, REPORT}
    files: dict[str, dict[str, Any]] = {}
    for area in OUTPUT_AREAS:
        base = root / area
        if not base.is_dir():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            rel = path.relative_to(root).as_posix()
            if rel == REPORT or any(rel.startswith(s + "/") for s in skip):
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files[rel] = {"sha256": digest, "bytes": path.stat().st_size}
    return files


def compare(a: Mapping[str, Any], b: Mapping[str, Any]) -> pd.DataFrame:
    """One row per file in either manifest: whether it is in both and has the same hash."""
    rows = []
    for rel in sorted(set(a) | set(b)):
        if rel not in a or rel not in b:
            state = f"only in {'the second' if rel not in a else 'the first'} run"
        else:
            state = "identical" if a[rel]["sha256"] == b[rel]["sha256"] else "differs"
        area = next((x for x in OUTPUT_AREAS[:-1] if rel.startswith(x + "/")), None)
        if area is None:  # reports: by sub-folder
            parts = rel.split("/")
            area = "/".join(parts[:2]) if len(parts) > 2 else "reports"
        rows.append({"file": rel, "area": area, "state": state})
    return pd.DataFrame(rows)


# --- input register ------------------------------------------------------------------------


def _lookup(raw: Mapping[str, Any], dotted: str) -> Any:
    node: Any = raw
    for part in dotted.split("."):
        node = node[part]
    return node


def _numeric_leaves(node: Any, prefix: str) -> list[str]:
    if isinstance(node, dict):
        return [
            k for name, child in node.items() for k in _numeric_leaves(child, f"{prefix}.{name}")
        ]
    is_number = isinstance(node, int | float) and not isinstance(node, bool)
    is_list = isinstance(node, list) and all(isinstance(v, int | float) for v in node)
    return [prefix] if is_number or is_list else []


def register_check(raw: Mapping[str, Any], register: Mapping[str, Any]) -> dict[str, Any]:
    entries = register["inputs"]
    keys = [e["key"] for e in entries]
    differ = []
    for e in entries:
        try:
            if _lookup(raw, e["key"]) != e["value"]:
                differ.append(e["key"])
        except (KeyError, TypeError):
            differ.append(e["key"])
    incomplete = [
        e["key"]
        for e in entries
        if e.get("basis") not in {"rule", "source"} or not str(e.get("reason", "")).strip()
    ]
    registered = set(keys)
    missing = [
        k
        for s in register["sections"]
        for k in _numeric_leaves(_lookup(raw, s), s)
        if k not in registered
    ]
    return {
        "entries": len(entries),
        "sections": list(register["sections"]),
        "duplicates": sorted(k for k, n in Counter(keys).items() if n > 1),
        "differ": differ,
        "incomplete": incomplete,
        "missing": missing,
        "by_stage": dict(sorted(Counter(int(e["stage"]) for e in entries).items())),
        "by_basis": dict(Counter(e["basis"] for e in entries)),
        "by_status": dict(Counter(e["status"] for e in entries)),
    }


# --- Build Record --------------------------------------------------------------------------


def record_rows(text: str, prefix: str) -> list[list[str]]:
    """Cells of the Build Record's table rows whose first cell is ``prefix`` and a number."""
    rows = []
    for line in text.splitlines():
        if re.match(rf"^\| {prefix}\d+ \|", line):
            rows.append([c.strip() for c in line.strip().strip("|").split(" | ")])
    return rows


def first_sentence(text: str) -> str:
    plain = re.sub(r"\s*\*\*\[[FAOU]\]\*\*", "", text).strip()
    match = re.match(r"(.+?[.?!])(\s|$)", plain)
    return (match.group(1) if match else plain).strip()


def open_items(text: str) -> dict[str, Any]:
    warnings = [
        {"id": r[0], "stage": r[1], "text": r[2], "status": r[-1]} for r in record_rows(text, "W")
    ]
    choices = [{"id": r[0], "stage": r[1], "status": r[-1]} for r in record_rows(text, "P")]
    questions = [
        {"id": r[0], "stage": r[1], "question": r[2], "status": r[-1]}
        for r in record_rows(text, "Q")
    ]
    charter = text.split("## 1. Charter", 1)[-1].split("\n## ", 1)[0]
    return {
        "warnings": warnings,
        "choices": choices,
        "questions": questions,
        "charter_open": "*open*" in charter,
    }


# --- report ---------------------------------------------------------------------------------


def write_report(path: Path, payload: Mapping[str, Any]) -> Path:
    reb, reg, items = payload["rebuild"], payload["register"], payload["open"]
    open_w = [w for w in items["warnings"] if w["status"].lower().startswith("open")]
    proposed = [c for c in items["choices"] if c["status"].lower().startswith("proposed")]
    open_q = [q for q in items["questions"] if q["status"].lower().startswith("open")]

    if reb is None:
        rebuild_answer = "not compared yet: it needs two full runs of the pipeline"
        rebuild_text = (
            "No two manifests were compared. Take one after each full run of the pipeline "
            "(`make pipeline`) and compare them: see the usage at the top of "
            "`scripts/close_out.py`."
        )
    else:
        table = pd.DataFrame(reb["rows"])
        counts = (
            table.groupby(["area", "state"]).size().unstack(fill_value=0).reset_index()
            if len(table)
            else pd.DataFrame()
        )
        other = table[table["state"] != "identical"]
        unexplained = [f for f in other["file"] if f not in EXPECTED_TO_DIFFER]
        n_same = int((table["state"] == "identical").sum())
        rebuild_answer = f"{n_same:,} of {len(table):,} files identical" + (
            f"; {len(other)} differ, all for a stated reason"
            if len(other) and not unexplained
            else f"; {len(unexplained)} differ without a stated reason"
            if unexplained
            else ""
        )
        diff_rows = [
            {
                "File": f,
                "State": s,
                "Reason": EXPECTED_TO_DIFFER.get(f, "**not explained**"),
            }
            for f, s in zip(other["file"], other["state"], strict=True)
        ]
        rebuild_text = (
            f"Manifests `{reb['first']}` ({reb['first_taken']}) and `{reb['second']}` "
            f"({reb['second_taken']}), compared file by file.\n\n"
            + md_table(counts.rename(columns={"area": "Area"}))
            + (
                "\n\nFiles that are not identical:\n\n" + md_table(pd.DataFrame(diff_rows))
                if diff_rows
                else ""
            )
        )

    reg_ok = not (reg["duplicates"] or reg["differ"] or reg["incomplete"] or reg["missing"])
    reg_answer = (
        f"all {reg['entries']} registered inputs have a rule or a source and match the "
        "configuration, and no number in a registered section is left out"
        if reg_ok
        else "the register has problems (section 2)"
    )
    reg_rows = pd.DataFrame(
        [{"Stage": s, "Inputs": n} for s, n in reg["by_stage"].items()]
        + [{"Stage": "All", "Inputs": reg["entries"]}]
    )
    problems = [
        f"* {label}: {', '.join(f'`{k}`' for k in keys)}"
        for label, keys in (
            ("Listed twice", reg["duplicates"]),
            ("Value differs from the configuration", reg["differ"]),
            ("No basis or no reason", reg["incomplete"]),
            ("Number in a registered section without an entry", reg["missing"]),
        )
        if keys
    ]
    warn_table = pd.DataFrame(
        [
            {
                "Warning": w["id"],
                "Stage": w["stage"],
                "In short": first_sentence(w["text"]),
                "Status": w["status"],
            }
            for w in open_w
        ]
    )
    by_stage = Counter(c["stage"] for c in proposed)
    choice_text = ", ".join(f"Stage {s}: {n}" for s, n in sorted(by_stage.items()))
    q_count = f"{len(open_q)} question{'s are' if len(open_q) != 1 else ' is'} open"
    charter = "not yet written" if items["charter_open"] else "written"
    basis = ", ".join(f"{k}: {v}" for k, v in reg["by_basis"].items())
    status = ", ".join(f"{k}: {v}" for k, v in reg["by_status"].items())
    sections = ", ".join(f"`{s}`" for s in reg["sections"])
    q_text = (
        "\n".join(f"* {q['id']} (Stage {q['stage']}): {q['question']}" for q in open_q) or "None."
    )

    text = f"""# Stage 9 - Close-out

{DISCLAIMER}

Generated by `scripts/close_out.py` from the pipeline's outputs, `config/input_register.yaml`
and `docs/BUILD_RECORD.md`.

**Question.** Does the pipeline rebuild identically, does every number it uses have a rule or
a source, and is every open limit listed?

**Answer.**

* Rebuild: {rebuild_answer}.
* Inputs: {reg_answer}.
* Open: {len(open_w)} of {len(items["warnings"])} warnings are open (section 3);
  {len(proposed)} of {len(items["choices"])} modelling choices await the analyst's
  confirmation; {q_count}; the charter is {charter}.

## 1. Rebuild

{rebuild_text}

## 2. Inputs

The register lists {reg["entries"]} inputs ({basis}; {status}). Every number under these
configuration sections must have an entry: {sections}.

{md_table(reg_rows)}

{"No problems." if reg_ok else chr(10).join(problems)}

## 3. Open warnings

Each warning's first sentence; the full text and its history are in the Build Record,
section 5.

{md_table(warn_table) if len(warn_table) else "None."}

## 4. Awaiting the analyst

* **Charter:** {charter} (Build Record, section 1).
* **Modelling choices:** {len(proposed)} proposed and not yet confirmed ({choice_text}).
* **Open questions:**

{q_text}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--manifest", metavar="LABEL", help="Hash the outputs as LABEL.")
    parser.add_argument(
        "--compare", nargs=2, metavar=("FIRST", "SECOND"), help="Compare two saved manifests."
    )
    args = parser.parse_args()
    cfg = config_from_args(args)
    root = find_project_root()
    manifest_dir = root / MANIFEST_DIR

    if args.manifest:
        files = take_manifest(root)
        taken = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        manifest_dir.mkdir(parents=True, exist_ok=True)
        out = manifest_dir / f"{args.manifest}.json"
        out.write_text(
            json.dumps({"label": args.manifest, "taken": taken, "files": files}, indent=1),
            encoding="utf-8",
        )
        logger.info("Manifest %s: %d files -> %s", args.manifest, len(files), out)

    rebuild = None
    if args.compare:
        first, second = (
            json.loads(
                require_file(manifest_dir / f"{label}.json", "Take it with --manifest").read_text(
                    encoding="utf-8"
                )
            )
            for label in args.compare
        )
        table = compare(first["files"], second["files"])
        rebuild = {
            "first": first["label"],
            "second": second["label"],
            "first_taken": first["taken"],
            "second_taken": second["taken"],
            "rows": table.to_dict(orient="records"),
        }
        differ = table[table["state"] != "identical"]
        logger.info("Rebuild: %d files, %d not identical", len(table), len(differ))
        for f in differ["file"]:
            logger.info("  not identical: %s", f)

    register = yaml.safe_load((root / "config" / "input_register.yaml").read_text("utf-8"))
    record = (root / "docs" / "BUILD_RECORD.md").read_text("utf-8")
    payload = {
        "rebuild": rebuild,
        "register": register_check(cfg.raw, register),
        "open": open_items(record),
    }
    logger.info("Wrote %s", write_report(root / REPORT, payload))


if __name__ == "__main__":
    main()
