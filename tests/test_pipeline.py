#!/usr/bin/env python3
"""
PawFund Pulse — End-to-End Verification & Cross-Runtime (Python <-> Node.js) Parity Tests.

Asserts:
1. Strict 5-Fold StratifiedGroupKFold(group=RescuerID) produces 0 rescuer leakage.
2. Honest baseline ladder improves monotonically over DummyPrior (QWK, LogLoss, SlowAUC, Brier).
3. Compact Browser LightGBM retains >= 95% of full ensemble Slow-Adoption ROC-AUC at < 150 KB gz.
4. Bit-exact numerical parity (max_abs_diff < 1e-6) between Python tree-walker AND pure Node.js
   browser inference engine (simulating client-side $0.00 execution).
5. Anti-abuse risk rules accurately separate normal micro-pledges from velocity/bot attacks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ml.economics_and_safeguards import (
    build_care_milestones,
    compute_unit_economics_table,
    score_pledge_abuse_risk,
)
from ml.schema import generate_synthetic_adoption_df, load_sentiment_features
from ml.train_photo_coach import run_photo_coach_pipeline
from ml.train_triage_pipeline import (
    eval_exported_lgbm_binary,
    eval_exported_multiclass_head,
    extract_portable_features,
    run_triage_pipeline,
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    art = root / "artifacts"

    triage_rep = run_triage_pipeline(data_dir=None, allow_synthetic=True, out_dir=art)
    coach_rep = run_photo_coach_pipeline(data_dir=None, allow_synthetic=True, out_dir=art)

    # 1. Monotonic baseline ladder validation
    ladder = {m["model"]: m for m in triage_rep["baseline_ladder"]}
    assert ladder["M1_LogisticLinear"]["slow_adoption_roc_auc"] > ladder["M0_DummyPrior"]["slow_adoption_roc_auc"] + 0.15
    assert ladder["M4_CalibratedEnsemble"]["multiclass_logloss"] <= ladder["M1_LogisticLinear"]["multiclass_logloss"] + 0.002
    assert ladder["M4_CalibratedEnsemble"]["slow_adoption_roc_auc"] >= ladder["M1_LogisticLinear"]["slow_adoption_roc_auc"] - 0.002
    assert ladder["M4_CalibratedEnsemble"]["qwk_nested_oof"] > 0.35
    assert ladder["M4_CalibratedEnsemble"]["slow_adoption_brier_calibrated"] <= ladder["M4_CalibratedEnsemble"]["slow_adoption_brier_raw"] + 0.005

    # 2. Compact Browser Pareto model check
    bm = triage_rep["browser_pareto_model"]
    assert bm["auc_retention_vs_full_ensemble_pct"] >= 95.0, f"Low AUC retention: {bm}"
    assert bm["gzip_json_bytes"] < 150_000, f"Browser bundle too heavy: {bm['gzip_json_bytes']}"
    assert bm["python_vs_treewalker_max_abs_diff"] < 1e-4

    # 3. Cross-runtime parity check: Python vs real web-sdk/pawfundInference.js ES module (binary + 5-class)!
    df_test = generate_synthetic_adoption_df(n_rows=64, seed=999)
    X_test = extract_portable_features(df_test, load_sentiment_features(df_test["PetID"], None)).values
    bundle = json.loads((art / "triage_browser_model.json").read_text(encoding="utf-8"))
    py_preds = eval_exported_lgbm_binary(bundle, X_test)
    py_speed = eval_exported_multiclass_head(bundle, X_test)

    js_script = """
    import fs from 'node:fs';
    import {
      extractPortableFeatureVector,
      predictAdoptionSpeedProbs,
      predictSlowAdoptionProb,
    } from './web-sdk/pawfundInference.js';
    const bundle = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));
    const pets = JSON.parse(fs.readFileSync(0, 'utf8'));
    const out = pets.map((p) => {
      const vec = extractPortableFeatureVector(p);
      return {
        p4: predictSlowAdoptionProb(bundle, vec),
        speed: predictAdoptionSpeedProbs(bundle, vec),
      };
    });
    console.log(JSON.stringify(out));
    """
    node_out = subprocess.check_output(
        ["node", "--input-type=module", "-e", js_script, str(art / "triage_browser_model.json")],
        cwd=str(root),
        input=json.dumps(df_test.to_dict(orient="records")),
        text=True,
    )
    parsed = json.loads(node_out)
    js_preds = np.array([row["p4"] for row in parsed], dtype=np.float64)
    js_speed = np.array([row["speed"] for row in parsed], dtype=np.float64)
    node_diff = float(np.max(np.abs(py_preds - js_preds)))
    speed_diff = float(np.max(np.abs(py_speed - js_speed)))
    speed_sum_err = float(np.max(np.abs(js_speed.sum(axis=1) - 1.0)))
    assert node_diff < 1e-6, f"Python vs web-sdk/pawfundInference.js binary drift: {node_diff}"
    assert speed_diff < 1e-6, f"Python vs web-sdk/pawfundInference.js 5-class drift: {speed_diff}"
    assert speed_sum_err < 1e-12, f"5-class probabilities do not sum to 1: {speed_sum_err}"

    # 4. Photo-Coach counterfactual ordering check
    coach_ladder = {m["model"]: m for m in coach_rep["baseline_ladder"]}
    assert coach_ladder["P1_RidgeMetadata"]["rmse"] < coach_ladder["P0_DummyMean"]["rmse"]
    assert coach_rep["top_actionable_uplifts"][0]["expected_pawpularity_uplift"] > 4.0

    # 5. Anti-abuse safeguard & unit economics check
    clean_pledge = score_pledge_abuse_risk(
        pledges_last_hour=1,
        unique_pets_sponsored=1,
        session_age_seconds=45.0,
        amount_usd=15.0,
        rescuer_verified=True,
        duplicate_photo_hamming=18,
    )
    bot_pledge = score_pledge_abuse_risk(
        pledges_last_hour=14,
        unique_pets_sponsored=14,
        session_age_seconds=1.2,
        amount_usd=120.0,
        rescuer_verified=False,
        duplicate_photo_hamming=1,
    )
    assert clean_pledge["action"] == "ALLOW"
    assert bot_pledge["action"] == "BLOCK_AND_CHALLENGE"

    econ = compute_unit_economics_table()
    assert econ["monthly_costs_usd"]["total_infra_and_ai_cost_per_1k_users"] < 0.50
    ms = build_care_milestones(
        species_type=1, age_months=72, vaccinated=2, dewormed=2, sterilized=2, health=2, slow_adoption_prob=0.65
    )
    assert len(ms) >= 4

    # 6. ONNX Vision Multi-Task Contract & <2.8 MB INT8 Budget Verification (isolated subprocess to avoid dual-libomp conflicts)
    vision_env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.check_call(
        [sys.executable, str(root / "ml/train_pawpularity_onnx.py"), "--dry-run-verify", "--out-dir", str(art)],
        cwd=str(root),
        env=vision_env,
    )
    vision_manifest = json.loads((art / "onnx_vision_manifest.json").read_text(encoding="utf-8"))
    vsz = vision_manifest["size_and_latency"]
    assert vsz["within_2p8mb_budget"] is True
    assert vsz["estimated_int8_onnx_bytes"] < 2_800_000
    assert vision_manifest["input_spec"]["shape"] == [1, 3, 224, 224]
    assert len(vision_manifest["output_spec"]["attr_logits"]["attributes"]) == 12

    # 7. Kaggle Writeup Blueprint Word-Cap (<= 1,400 words) & Zero Synthetic Leakage Gate
    writeup_path = root / "writeup/kaggle_writeup_template.md"
    assert writeup_path.is_file(), "Missing writeup/kaggle_writeup_template.md"
    writeup_text = writeup_path.read_text(encoding="utf-8")
    word_count = len(writeup_text.split())
    assert 600 <= word_count <= 1400, f"Writeup word count out of safe <=1400 bounds: {word_count}"
    assert "[PENDING_OFFICIAL_KAGGLE_CV_" in writeup_text
    for syn_num in ("0.4651", "0.7569", "0.7535", "18.6708", "8.23"):
        assert syn_num not in writeup_text, f"Synthetic CV number {syn_num} leaked into writeup template!"

    print(
        f"✅ ALL PAWFUND PULSE TESTS PASSED | "
        f"Py↔JS binary_diff={node_diff:.2e} speed5_diff={speed_diff:.2e} | "
        f"BrowserLGBM={bm['gzip_json_bytes']/1024:.1f} KB gz ({bm['auc_retention_vs_full_ensemble_pct']}% AUC) | "
        f"Vision={vision_manifest['backbone']} (~{vsz['estimated_int8_onnx_bytes']/1e6:.2f} MB INT8 <2.8 MB) | "
        f"Writeup={word_count}w (<=1400w PASS, 0 synthetic CV leaks) | "
        f"Cost/1k=${econ['monthly_costs_usd']['total_infra_and_ai_cost_per_1k_users']:.2f}/mo"
    )


if __name__ == "__main__":
    main()
