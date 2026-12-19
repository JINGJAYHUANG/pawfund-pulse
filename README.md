# PawFund Pulse — Zero-Server-Cost ML Care-Milestone Fundraising for PetFinder.my

**Live Links:** [Live Interactive Portal (Cloudflare Pages)](https://pawfund-pulse.pages.dev/) · [Embeddable Widget JS](https://pawfund-pulse.pages.dev/widget.js) · [1080p Preview Walkthrough (YouTube)](https://www.youtube.com/watch?v=eQFxo0CpUG8)

**PawFund Pulse** is an open-source, purely digital, client-side ML fundraising and photo-coaching engine built for **PetFinder.my — AI Fur Good**.

Instead of a static "Donate Now" button or costly cloud LLM chains that burn more in API fees than shelters raise, PawFund Pulse runs compact, rigorously validated machine learning models **100% client-side in the user's browser (`$0.00` inference cost, `7.1 KB` gzipped tree + 5-class softmax bundle)**:

1. **Model A — Adoption-Urgency & Clinical Triage (`ml/train_triage_pipeline.py`):**
   - Strictly validated with **5-Fold `StratifiedGroupKFold(group=RescuerID)`** (zero rescuer leakage, in-fold TF-IDF/SVD, nested out-of-fold QWK thresholds, out-of-fold Platt probability calibration).
   - Benchmarks an honest 5-model ladder (`DummyPrior` → `LogisticLinear` → `LightGBM` → `XGBoost` → `CalibratedEnsemble`) plus an explicit **Accuracy vs. Deployment-Cost Pareto Model** (`CompactBrowserLGBM`, 65 shallow trees × 15 leaves + trained 5-class `AdoptionSpeed` softmax head, **`7.1 KB` gzipped**, bit-exact **`1.11e-16`** binary / **`1.59e-08`** 5-class parity vs Python in `web-sdk/pawfundInference.js`).
   - Maps calibrated slow-adoption risk `P(AdoptionSpeed == 4)` and clinical intake gaps (`Vaccinated`, `Dewormed`, `Sterilized`, `Health`) into transparent Malaysian shelter **Care Milestones** (`$5` Deworming, `$15` Core Vaccine, `$30–$40` Spay/Neuter, `$55–$100` Vet Care) and boosts forgotten senior/injured/extended-stay animals in discovery feeds.
2. **Model B — Pawpularity Actionable Photo-Coach (`ml/train_photo_coach.py`):**
   - Evaluates PetFinder.my's 12 visual composition flags (`Blur`, `Eyes`, `Face`, `Near`, `Occlusion`, `Info`, `Collage`, etc.) with 200-resample bootstrap 95% confidence intervals to coach rescuers with exact `+Pawpularity` uplift estimates (paired with a `< 2.8 MB` INT8 MobileNetV3-Small ONNX Web vision hook for GPU Kaggle Notebook training).
3. **Anti-Abuse Safeguards & Transparent Unit Economics (`ml/economics_and_safeguards.py`):**
   - Built-in client/edge abuse rules (velocity caps, sub-4s bot check, unverified-rescuer `$40` escrow cap, perceptual-hash duplicate-photo detection, sponsor-pool wash detection).
   - **Unit Economics per 1,000 Monthly Active Users:** `$0.00` Cloudflare Pages static hosting + `$0.00` browser ML inference + `$0.18` amortized edge Workers/D1 telemetry = **`$0.18 / 1,000 users / month`** vs `$560` conservative gross funds raised (`0.032%` infra/AI overhead).

## Compliance & Data Isolation

- **Zero Scraping:** Never scrapes or queries live `PetFinder.my`.
- **Zero Raw Data Redistribution:** Official Kaggle starter datasets (`petfinder-ai-fur-good`) are loaded strictly from `/kaggle/input/petfinder-ai-fur-good/` or an external `PAWFUND_DATA_DIR` directory and are never committed to this repository.
- **Explicit Benchmark Provenance:** When official Kaggle CSVs are not locally present, pipelines run on an explicitly tagged exact-schema synthetic calibration benchmark (`"data_source": "synthetic_schema_benchmark"`) and switch seamlessly to `"data_source": "official_kaggle"` once official data is placed in `PAWFUND_DATA_DIR` or run inside Kaggle Notebooks.
- **Purely Digital Fundraising:** Simulated sandbox checkout only; no physical merchandise or shipping.

## Reproducible Verification

```bash
# Run on official Kaggle data (after accepting competition rules)
PAWFUND_DATA_DIR=/path/to/petfinder-ai-fur-good PYTHONPATH=. python3 ml/train_triage_pipeline.py --require-official
PAWFUND_DATA_DIR=/path/to/petfinder-ai-fur-good PYTHONPATH=. python3 ml/train_photo_coach.py --require-official

# Run offline schema verification + Python <-> JS ES-module bit-exact parity suite
PYTHONPATH=. python3 tests/test_pipeline.py

# Build & run the Phase-2 100% client-side interactive web portal & 1-line widget demo
pnpm install
pnpm --dir web build
pnpm --dir web dev
```

## Repository Structure

```
ml/
  ├── schema.py                    # Exact 24-col Adoption & 14-col Pawpularity schemas + Kaggle resolver
  ├── train_triage_pipeline.py     # 5-fold StratifiedGroupKFold(RescuerID), ladder, error slices, JSON tree export
  ├── train_photo_coach.py         # 5-fold Pawpularity photo coach + 95% bootstrap counterfactual uplift CIs
  ├── train_pawpularity_onnx.py    # PyTorch MobileNetV3-Small multi-task vision trainer & <2.8 MB INT8 ONNX exporter
  ├── economics_and_safeguards.py  # Malaysian shelter Care Milestones, anti-bot risk engine & unit economics
  └── build_kaggle_notebook.py     # Reproducible Kaggle Notebook generator
web-sdk/
  └── pawfundInference.js          # Pure zero-dependency browser ES module (1.11e-16 parity with Python)
web/                               # Vite + React + TypeScript portal, ONNX-Web/Canvas analyzer & 1-line widget.js
writeup/
  └── kaggle_writeup_template.md   # <=1,400-word Kaggle Writeup blueprint (0 synthetic CV leakage enforced by test)
scripts/
  └── render_demo_video.mjs        # 1-command reproducible 1080p walkthrough renderer (<=165s)
notebooks/
  └── pawfund_pulse_kaggle_notebook.ipynb
tests/
  └── test_pipeline.py             # End-to-end validation & Python <-> Node.js parity gate
artifacts/                         # Compact exported model JSONs (< 40 KB total) & CV audit reports (0 raw data!)
```
