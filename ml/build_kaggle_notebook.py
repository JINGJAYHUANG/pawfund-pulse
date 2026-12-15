#!/usr/bin/env python3
"""Generates a clean, self-contained, reproducible Kaggle Notebook (.ipynb)
ready to run end-to-end on `/kaggle/input/petfinder-ai-fur-good/`."""

from __future__ import annotations

import json
from pathlib import Path


def make_cell(cell_type: str, source: str) -> dict:
    lines = [ln + "\n" for ln in source.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cell = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(out_path: Path) -> None:
    cells = [
        make_cell(
            "markdown",
            """# PawFund Pulse — PetFinder.my AI Fur Good ($0-Inference Client-Side Fundraising ML)

**Overview:** Reproducible end-to-end training, strict `StratifiedGroupKFold(group=RescuerID)` validation, honest 5-model baseline ladder, subgroup error analysis, Pawpularity counterfactual photo-coaching, and compact zero-server-cost browser artifact export (`< 100 KB` gzipped -> `$0.00` inference cost per 1,000 users!).

- **Zero Scraping:** Uses ONLY the official `petfinder-ai-fur-good` Kaggle starter datasets (`/kaggle/input/petfinder-ai-fur-good/`).
- **Zero Rescuer Leakage:** Every split groups strictly by `RescuerID`, with in-fold TF-IDF/SVD, out-of-fold Platt probability calibration, and nested out-of-fold QWK threshold fitting.
- **Pareto Deployment Analysis:** Benchmarks Full Research Ensemble (`LightGBM + XGBoost + TF-IDF SVD`) against our Compact Client-Side Browser `LightGBM` (`65 trees × 15 leaves` + trained 5-class `AdoptionSpeed` linear head) exported bit-for-bit to pure browser JSON.""",
        ),
        make_cell(
            "code",
            """import os, sys, json
from pathlib import Path

# Auto-detect Kaggle input directory vs local repo checkout
if Path('/kaggle/input/petfinder-ai-fur-good').exists():
    os.environ['PAWFUND_DATA_DIR'] = '/kaggle/input/petfinder-ai-fur-good'
print('PAWFUND_DATA_DIR =', os.environ.get('PAWFUND_DATA_DIR', '(auto-detect / synthetic fallback)'))""",
        ),
        make_cell(
            "code",
            """from ml.train_triage_pipeline import run_triage_pipeline
from ml.train_photo_coach import run_photo_coach_pipeline

triage_report = run_triage_pipeline(out_dir=Path('artifacts'))
coach_report = run_photo_coach_pipeline(out_dir=Path('artifacts'))

print('Data Source:', triage_report['data_source'])
print('\\n=== Model A: 5-Fold StratifiedGroupKFold(RescuerID) Baseline Ladder ===')
for row in triage_report['baseline_ladder']:
    print(row)

print('\\n=== Compact Client-Side Browser Model Pareto Check ===')
print(json.dumps(triage_report['browser_pareto_model'], indent=2))""",
        ),
        make_cell(
            "code",
            """print('=== Subgroup Error Analysis (Species / Age / Health / Fee / Rescuer Volume) ===')
for dim, rows in triage_report['subgroup_error_analysis'].items():
    print(f'\\n[{dim}]')
    for r in rows:
        print(' ', r)

print('\\n=== Model B: Pawpularity Photo-Coach Counterfactual Uplifts (95% Bootstrap CI) ===')
for r in coach_report['top_actionable_uplifts']:
    print(f"  {r['attribute']:14s}: {r['expected_pawpularity_uplift']:+5.2f} [{r['ci_95_low']:+.2f}, {r['ci_95_high']:+.2f}] — {r['fix_title']}")

print('\\n=== Unit Economics per 1,000 Monthly Active Users ===')
print(json.dumps(triage_report['unit_economics'], indent=2))""",
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_notebook(Path("notebooks/pawfund_pulse_kaggle_notebook.ipynb"))
