"""
Exact PetFinder.my starter dataset schema definitions, Kaggle/local data resolver,
and documented synthetic calibration benchmark generator.

Compliance guarantees:
- ZERO scraping or live requests to PetFinder.my.
- Raw Kaggle starter datasets are read ONLY from external data directories
  (`/kaggle/input/petfinder-ai-fur-good/` or `PAWFUND_DATA_DIR`) and NEVER copied
  or redistributed inside this public repository.
- Any run using the synthetic schema benchmark explicitly tags
  `data_source = "synthetic_schema_benchmark"` in all outputs so synthetic metrics
  are never conflated with real PetFinder.my Kaggle data.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Exact 24 columns of petfinder-adoption-prediction/train/train.csv
ADOPTION_COLUMNS = [
    "Type",
    "Name",
    "Age",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "Quantity",
    "Fee",
    "State",
    "RescuerID",
    "VideoAmt",
    "Description",
    "PetID",
    "PhotoAmt",
    "AdoptionSpeed",
]

# Exact 12 photo-composition binary attributes of petfinder-pawpularity-score/train.csv
PAWPULARITY_ATTRS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

PAWPULARITY_COLUMNS = ["Id", *PAWPULARITY_ATTRS, "Pawpularity"]

# Official Malaysian StateID -> StateName mapping from PetFinder.my StateLabels.csv
MALAYSIA_STATES = {
    41326: "Selangor",
    41401: "Kuala Lumpur",
    41327: "Penang",
    41336: "Johor",
    41330: "Perak",
    41332: "Negeri Sembilan",
    41324: "Melaka",
    41325: "Kedah",
    41335: "Pahang",
    41345: "Sabah",
    41342: "Sarawak",
    41361: "Terengganu",
    41367: "Kelantan",
    41328: "Perlis",
}


@dataclass(frozen=True)
class DataResolution:
    adoption_csv: Optional[Path]
    sentiment_dir: Optional[Path]
    pawpularity_csv: Optional[Path]
    source_mode: str  # "official_kaggle" | "synthetic_schema_benchmark"
    notes: str


def resolve_data_paths(explicit_dir: Optional[str] = None) -> DataResolution:
    """Finds official PetFinder.my starter CSVs without hardcoding any user home path."""
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    env_dir = os.environ.get("PAWFUND_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            Path("/kaggle/input/petfinder-ai-fur-good"),
            Path("/kaggle/input"),
        ]
    )

    adoption_csv: Optional[Path] = None
    sentiment_dir: Optional[Path] = None
    pawpularity_csv: Optional[Path] = None

    for root in candidates:
        if not root.exists():
            continue
        for rel in [
            "petfinder-adoption-prediction/train/train.csv",
            "petfinder-adoption-prediction/train.csv",
            "train/train.csv",
            "train.csv",
        ]:
            p = root / rel
            if p.is_file() and adoption_csv is None:
                # Confirm it has AdoptionSpeed column (not pawpularity train.csv)
                try:
                    cols = pd.read_csv(p, nrows=1).columns.tolist()
                    if "AdoptionSpeed" in cols and "RescuerID" in cols:
                        adoption_csv = p
                        for srel in [
                            "petfinder-adoption-prediction/train_sentiment",
                            "train_sentiment",
                        ]:
                            sd = root / srel
                            if sd.is_dir():
                                sentiment_dir = sd
                                break
                except Exception:
                    pass

        for rel in [
            "petfinder-pawpularity-score/train.csv",
            "pawpularity_train.csv",
        ]:
            p = root / rel
            if p.is_file() and pawpularity_csv is None:
                try:
                    cols = pd.read_csv(p, nrows=1).columns.tolist()
                    if "Pawpularity" in cols and "Blur" in cols:
                        pawpularity_csv = p
                except Exception:
                    pass

    if adoption_csv is not None:
        return DataResolution(
            adoption_csv=adoption_csv,
            sentiment_dir=sentiment_dir,
            pawpularity_csv=pawpularity_csv,
            source_mode="official_kaggle",
            notes=f"Loaded official PetFinder starter CSV ({adoption_csv.name})",
        )

    return DataResolution(
        adoption_csv=None,
        sentiment_dir=None,
        pawpularity_csv=None,
        source_mode="synthetic_schema_benchmark",
        notes=(
            "Official Kaggle starter CSVs not yet downloaded (requires accepting rules at "
            "https://www.kaggle.com/competitions/petfinder-ai-fur-good/rules). "
            "Running documented exact-schema synthetic calibration benchmark."
        ),
    )


def load_sentiment_features(
    pet_ids: pd.Series, sentiment_dir: Optional[Path]
) -> pd.DataFrame:
    """Loads Google NLP sentiment score/magnitude from official train_sentiment/*.json when present."""
    if sentiment_dir is None or not sentiment_dir.is_dir():
        return pd.DataFrame(
            {
                "sent_score": np.zeros(len(pet_ids), dtype=np.float32),
                "sent_magnitude": np.zeros(len(pet_ids), dtype=np.float32),
                "sent_available": np.zeros(len(pet_ids), dtype=np.int8),
            },
            index=pet_ids.index,
        )

    scores = np.zeros(len(pet_ids), dtype=np.float32)
    mags = np.zeros(len(pet_ids), dtype=np.float32)
    avail = np.zeros(len(pet_ids), dtype=np.int8)
    for i, pid in enumerate(pet_ids.astype(str)):
        fp = sentiment_dir / f"{pid}.json"
        if fp.is_file():
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
                ds = obj.get("documentSentiment", {})
                scores[i] = float(ds.get("score", 0.0))
                mags[i] = float(ds.get("magnitude", 0.0))
                avail[i] = 1
            except Exception:
                pass
    return pd.DataFrame(
        {"sent_score": scores, "sent_magnitude": mags, "sent_available": avail},
        index=pet_ids.index,
    )


def generate_synthetic_adoption_df(
    n_rows: int = 14_993, seed: int = 20261215
) -> pd.DataFrame:
    """
    Generates an exact-schema 14,993-row synthetic benchmark mirroring PetFinder.my's
    Adoption Prediction distribution (multi-pet RescuerID clusters, Malaysian states,
    care gaps, age/health/fee effects, and realistic adoption descriptions).
    Strictly for offline pipeline verification & public demo — NEVER reported as real Kaggle CV.
    """
    rng = np.random.default_rng(seed)

    # Power-law RescuerID clusters (~5,500 distinct rescuers: solo rescuers + large shelters)
    n_rescuers = 5_400
    weights = rng.pareto(a=1.6, size=n_rescuers) + 0.25
    weights /= weights.sum()
    rescuer_idx = rng.choice(n_rescuers, size=n_rows, p=weights)
    rescuer_ids = np.array([f"rescuer_{idx:05d}" for idx in rescuer_idx])
    rescuer_latent = rng.normal(0.0, 0.42, size=n_rescuers)

    pet_type = rng.choice([1, 2], size=n_rows, p=[0.54, 0.46])  # 1=Dog, 2=Cat
    age = np.clip(
        np.round(rng.lognormal(mean=1.65, sigma=1.18, size=n_rows)).astype(int),
        0,
        180,
    )
    breed1 = np.where(
        pet_type == 1,
        rng.choice([307, 179, 109, 205, 141, 189, 218], size=n_rows, p=[0.58, 0.12, 0.08, 0.07, 0.06, 0.05, 0.04]),
        rng.choice([266, 265, 299, 264, 292, 285, 247], size=n_rows, p=[0.52, 0.18, 0.09, 0.07, 0.05, 0.05, 0.04]),
    )
    breed2 = np.where(rng.random(n_rows) < 0.72, 0, rng.integers(1, 308, size=n_rows))
    gender = rng.choice([1, 2, 3], size=n_rows, p=[0.37, 0.48, 0.15])
    color1 = rng.integers(1, 8, size=n_rows)
    color2 = np.where(rng.random(n_rows) < 0.35, 0, rng.integers(1, 8, size=n_rows))
    color3 = np.where(rng.random(n_rows) < 0.75, 0, rng.integers(1, 8, size=n_rows))
    maturity = rng.choice([1, 2, 3, 4], size=n_rows, p=[0.22, 0.65, 0.12, 0.01])
    fur = rng.choice([1, 2, 3], size=n_rows, p=[0.59, 0.35, 0.06])

    # 1=Yes, 2=No, 3=Not Sure
    vaccinated = rng.choice([1, 2, 3], size=n_rows, p=[0.39, 0.48, 0.13])
    dewormed = rng.choice([1, 2, 3], size=n_rows, p=[0.56, 0.32, 0.12])
    sterilized = np.where(
        age < 6,
        rng.choice([1, 2, 3], size=n_rows, p=[0.07, 0.81, 0.12]),
        rng.choice([1, 2, 3], size=n_rows, p=[0.35, 0.51, 0.14]),
    )
    # 1=Healthy, 2=Minor Injury, 3=Serious Injury
    health = rng.choice([1, 2, 3], size=n_rows, p=[0.945, 0.048, 0.007])
    quantity = rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.77, 0.11, 0.06, 0.04, 0.02])
    fee = np.where(
        rng.random(n_rows) < 0.82,
        0,
        rng.choice([20, 50, 100, 150, 200, 300, 500], size=n_rows, p=[0.14, 0.28, 0.25, 0.12, 0.10, 0.07, 0.04]),
    )
    state_keys = list(MALAYSIA_STATES.keys())
    state_probs = np.array([0.56, 0.25, 0.055, 0.035, 0.028, 0.018, 0.014, 0.010, 0.008, 0.006, 0.006, 0.004, 0.004, 0.002])
    state_probs /= state_probs.sum()
    state = rng.choice(state_keys, size=n_rows, p=state_probs)
    photo_amt = np.clip(rng.poisson(lam=3.6, size=n_rows), 0, 25).astype(float)
    video_amt = np.where(rng.random(n_rows) < 0.96, 0, rng.integers(1, 4, size=n_rows))

    # Realistic text descriptions correlated with care gaps, age, health, and urgency
    urgent_phrases = [
        "Rescued stray with minor wound, needs vet checkup and sponsor support.",
        "Urgent foster needed; recovering from tick fever and deworming treatment.",
        "Abandoned senior companion looking for patient adopter and care fund.",
        "Found near market, shy at first, needs vaccination and neutering.",
    ]
    healthy_phrases = [
        "Playful, affectionate, litter-trained and great with families.",
        "Friendly, energetic, vaccinated and ready for a loving forever home.",
        "Sweet temperament, loves cuddles and indoor naps, healthy appetite.",
        "Gentle rescue puppy/kitten socialized with kids and other pets.",
    ]
    short_phrases = ["Cute pet for adoption.", "Looking for home.", ""]

    # Latent slow-adoption risk driving ordinal AdoptionSpeed in {0,1,2,3,4}
    is_mixed = ((breed1 == 307) | (breed1 == 266)).astype(float)
    care_gaps = ((vaccinated == 2).astype(float) + (dewormed == 2).astype(float) + (sterilized == 2).astype(float))
    has_urgent_text = (
        (health > 1) | ((age >= 36) & (rng.random(n_rows) < 0.55)) | ((care_gaps >= 2) & (rng.random(n_rows) < 0.35))
    )

    descriptions = []
    names = []
    for i in range(n_rows):
        species_w = "dog" if pet_type[i] == 1 else "cat"
        st_name = MALAYSIA_STATES[int(state[i])]
        r = rng.random()
        if r < 0.09:
            desc = short_phrases[int(rng.integers(0, len(short_phrases)))]
        elif has_urgent_text[i]:
            p1 = urgent_phrases[int(rng.integers(0, len(urgent_phrases)))]
            desc = f"{p1} Located in {st_name}. Sweet {species_w}, age {age[i]} months."
        else:
            p1 = healthy_phrases[int(rng.integers(0, len(healthy_phrases)))]
            desc = f"{p1} Located in {st_name}. Adoption {species_w}, age {age[i]} months."
        descriptions.append(desc)
        names.append("" if rng.random() < 0.08 else f"Pet{i % 900}")

    latent = (
        0.52 * np.log1p(age)
        + 0.45 * is_mixed
        + 0.28 * (health - 1)
        + 0.24 * (quantity > 1).astype(float)
        - 0.24 * np.log1p(photo_amt)
        - 0.22 * (sterilized == 1).astype(float)
        - 0.16 * (vaccinated == 1).astype(float)
        - 0.18 * (pet_type == 2).astype(float)
        + 0.14 * (fee > 100).astype(float)
        + 0.58 * has_urgent_text.astype(float)
        + rescuer_latent[rescuer_idx]
        + rng.normal(0.0, 0.92, size=n_rows)
    )

    # Quantile thresholds mirroring real PetFinder AdoptionSpeed proportions:
    # ~2.7% (0), ~20.6% (1), ~26.9% (2), ~21.7% (3), ~28.0% (4 = not adopted within 100 days)
    q = np.quantile(latent, [0.027, 0.233, 0.502, 0.719])
    adoption_speed = np.digitize(latent, q).astype(int)

    df = pd.DataFrame(
        {
            "Type": pet_type,
            "Name": names,
            "Age": age,
            "Breed1": breed1,
            "Breed2": breed2,
            "Gender": gender,
            "Color1": color1,
            "Color2": color2,
            "Color3": color3,
            "MaturitySize": maturity,
            "FurLength": fur,
            "Vaccinated": vaccinated,
            "Dewormed": dewormed,
            "Sterilized": sterilized,
            "Health": health,
            "Quantity": quantity,
            "Fee": fee,
            "State": state,
            "RescuerID": rescuer_ids,
            "VideoAmt": video_amt,
            "Description": descriptions,
            "PetID": [f"syn_{i:06x}" for i in range(n_rows)],
            "PhotoAmt": photo_amt,
            "AdoptionSpeed": adoption_speed,
        }
    )
    return df[ADOPTION_COLUMNS]


def generate_synthetic_pawpularity_df(
    n_rows: int = 9_912, seed: int = 20261216
) -> pd.DataFrame:
    """
    Generates an exact-schema 9,912-row synthetic benchmark mirroring PetFinder.my's
    Pawpularity Contest 12 binary composition flags + page-view engagement score (1..100).
    """
    rng = np.random.default_rng(seed)
    probs = {
        "Subject Focus": 0.028,
        "Eyes": 0.773,
        "Face": 0.904,
        "Near": 0.861,
        "Action": 0.010,
        "Accessory": 0.068,
        "Group": 0.129,
        "Collage": 0.050,
        "Human": 0.166,
        "Occlusion": 0.172,
        "Info": 0.061,
        "Blur": 0.070,
    }
    data = {"Id": [f"paw_{i:06x}" for i in range(n_rows)]}
    for col, p in probs.items():
        data[col] = (rng.random(n_rows) < p).astype(int)

    # Enforce realistic visual correlations (Blur suppresses Eyes visibility; Collage correlates with Info)
    blur_mask = data["Blur"] == 1
    data["Eyes"] = np.where(blur_mask & (rng.random(n_rows) < 0.65), 0, data["Eyes"])
    data["Info"] = np.where((data["Collage"] == 1) & (rng.random(n_rows) < 0.35), 1, data["Info"])

    # Empirical-style composition signal + heavy real-world photo aesthetic variance (SD ~19)
    score = (
        34.5
        + 4.8 * data["Eyes"]
        + 4.2 * data["Face"]
        + 3.6 * data["Near"]
        + 3.1 * data["Subject Focus"]
        + 2.4 * data["Accessory"]
        + 1.8 * data["Group"]
        - 10.6 * data["Blur"]
        - 5.8 * data["Occlusion"]
        - 4.9 * data["Info"]
        - 3.4 * data["Collage"]
        + 0.7 * data["Human"]
        + 1.2 * data["Action"]
        + rng.normal(0.0, 18.8, size=n_rows)
    )
    data["Pawpularity"] = np.clip(np.round(score), 1, 100).astype(int)
    return pd.DataFrame(data)[PAWPULARITY_COLUMNS]
