#!/usr/bin/env python3
"""Build LUDB 1/16 seed-0 boundary localization table for the paper/rebuttal."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Reviewer table models (LUDB 1/16, seed 0).
MODELS = [
    {
        "key": "supervised_fcn",
        "label": "FCN",
        "metrics": REPO
        / "baseline/results/resnet18_scratch_fcn_ludb_1over16/boundary_metrics.json",
    },
    {
        "key": "supervised_unet",
        "label": "R-U-Net supervised",
        "metrics": REPO
        / "baseline/results/resnet18_scratch_unet_ludb_1over16/boundary_metrics.json",
    },
    {
        "key": "mean_teacher",
        "label": "R-U-Net MT",
        "metrics": REPO
        / "baseline/results/resnet18_mean_teacher_unet_ludb_1over16/boundary_metrics.json",
    },
    {
        "key": "boundary_mt",
        "label": "R-U-Net Boundary MT",
        "metrics": REPO
        / "baseline/results/resnet18_mean_teacher_boundary_unet_ludb_1over16/boundary_metrics.json",
    },
]

COLUMNS = [
    ("model", "Model"),
    ("p_onset", "P onset"),
    ("p_offset", "P offset"),
    ("qrs_onset", "QRS onset"),
    ("qrs_offset", "QRS offset"),
    ("t_onset", "T onset"),
    ("t_offset", "T offset"),
    ("macro_f1", "Detection macro F1"),
    ("match_rate", "Match rate"),
]


def _fmt_ms(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def _fmt_rate(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def row_from_metrics(label: str, report: dict) -> dict:
    b = report.get("boundary_mae", {})
    det = report.get("detection", {})

    def mae(wave: str, edge: str) -> float | None:
        return b.get(wave, {}).get(edge, {}).get("mae_ms")

    return {
        "model": label,
        "p_onset": mae("P", "onset"),
        "p_offset": mae("P", "offset"),
        "qrs_onset": mae("QRS", "onset"),
        "qrs_offset": mae("QRS", "offset"),
        "t_onset": mae("T", "onset"),
        "t_offset": mae("T", "offset"),
        "macro_f1": det.get("macro_f1"),
        "match_rate": det.get("match_rate_vs_gt"),
    }


def to_markdown(rows: list[dict]) -> str:
    header = "| " + " | ".join(title for _, title in COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [
        "# LUDB 1/16 boundary localization (seed 0)",
        "",
        "Mean absolute onset/offset error in milliseconds (lower is better).",
        "Matching: greedy temporal IoU ≥ 0.1 within each wave class; MAE on matched pairs only @ 250 Hz.",
        "",
        header,
        sep,
    ]
    for row in rows:
        cells = []
        for key, _ in COLUMNS:
            val = row[key]
            if key == "model":
                cells.append(str(val))
            elif key in ("macro_f1", "match_rate"):
                cells.append(_fmt_rate(val))
            else:
                cells.append(_fmt_ms(val))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "baseline/results/paper_benchmark",
    )
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    for model in MODELS:
        path = model["metrics"]
        if not path.exists():
            missing.append(str(path))
            continue
        report = json.loads(path.read_text())
        rows.append(row_from_metrics(model["label"], report))

    if missing:
        raise SystemExit(
            "Missing boundary_metrics.json files:\n  " + "\n  ".join(missing)
        )

    csv_path = out_dir / "ludb_1over16_boundary_localization.csv"
    md_path = out_dir / "ludb_1over16_boundary_localization.md"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k, _ in COLUMNS])
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in out:
                if key != "model" and out[key] is not None:
                    out[key] = f"{out[key]:.6f}"
            writer.writerow(out)

    md_path.write_text(to_markdown(rows), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(to_markdown(rows))


if __name__ == "__main__":
    main()
