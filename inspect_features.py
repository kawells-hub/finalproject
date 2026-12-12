
from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path(r"C:\Users\katie\Documents\bigdata\EWA-DB")

# Speaker demographics and eligibility
speakers = pd.read_csv(ROOT / "SPEAKERS.TSV", sep="\t")

print("===== SPEAKER COUNTS =====")
print(speakers["DIAGNOSIS"].value_counts())

print("\n===== INCLUSION CRITERIA =====")
print(pd.crosstab(
    speakers["DIAGNOSIS"],
    speakers["INCLUSIVE_CRITERIA"]
))

print("\n===== AUDIO AVAILABILITY =====")
print(pd.crosstab(
    speakers["DIAGNOSIS"],
    speakers["PUBLISH_AGREEMENT"]
))

print("\n===== AGE DISTRIBUTION =====")
print(speakers.groupby("DIAGNOSIS")["AGE"].describe())

print("\n===== SEX DISTRIBUTION =====")
print(pd.crosstab(
    speakers["DIAGNOSIS"],
    speakers["SEX"]
))

# Inspect feature availability
records = []

for group in ["Healthy", "Parkinson"]:
    print(f"\nProcessing {group}...")

    for path in (ROOT / group).rglob("*.json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        neuro = data.get("NeuroSpeech") or {}
        gemaps = data.get("OpenSmile-GeMAPS") or {}
        trill = data.get("TRILL-distill-embedding") or []

        def count_valid(features):
            return sum(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and np.isfinite(v)
                for v in features
            )

        records.append({
            "diagnosis": group,
            "speaker": path.parent.parent.name,
            "task": path.parent.name,
            "audio_available": path.with_suffix(".wav").exists(),
            "neuro_features": len(neuro),
            "neuro_valid": count_valid(neuro.values()),
            "gemaps_features": len(gemaps),
            "gemaps_valid": count_valid(gemaps.values()),
            "trill_features": len(trill),
            "trill_valid": count_valid(trill)
        })

df = pd.DataFrame(records)

print("\n===== TASK RESPONSE COUNTS =====")
print(pd.crosstab(df["diagnosis"], df["task"]))

print("\n===== FEATURE DIMENSIONS =====")
print(df[[
    "neuro_features",
    "gemaps_features",
    "trill_features"
]].describe())

print("\n===== FEATURE AVAILABILITY BY TASK =====")
print(df.groupby(["diagnosis", "task"])[[
    "neuro_valid",
    "gemaps_valid",
    "trill_valid"
]].mean().round(2))

print("\n===== FEATURES BY AUDIO AVAILABILITY =====")
print(df.groupby("audio_available")[[
    "neuro_valid",
    "gemaps_valid",
    "trill_valid"
]].mean().round(2))

print("\n===== COMPLETE TRILL EMBEDDINGS =====")
print(pd.crosstab(
    df["diagnosis"],
    df["trill_valid"] == 2048
))

print("\n===== TOTAL VALID FEATURE VALUES =====")
print(df[[
    "neuro_valid",
    "gemaps_valid",
    "trill_valid"
]].sum())

df.to_csv("feature_availability.csv", index=False)
