
from pathlib import Path
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(r"../EWA-DB")

GROUPS = ["Healthy", "Parkinson"]
TASKS = ["naming", "pataka", "phonation", "picture"]

speakers = pd.read_csv(ROOT / "SPEAKERS.TSV", sep="\t")

# Restrict the dataset to eligible speakers.
speakers = speakers[
    speakers["DIAGNOSIS"].isin(GROUPS)
    & (speakers["INCLUSIVE_CRITERIA"] == True)
].copy()

# Replace implausible ages with missing values.
speakers.loc[
    ~speakers["AGE"].between(0, 120), "AGE"
] = np.nan


def extract_acoustic(data):
    features = {}

    for section in ["NeuroSpeech", "OpenSmile-GeMAPS"]:
        for key, value in (data.get(section) or {}).items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and np.isfinite(value)
            ):
                features[f"{section}_{key}"] = value

    return features


def extract_trill(data):
    embedding = np.asarray(
        data["TRILL-distill-embedding"],
        dtype=np.float32
    )

    if embedding.shape != (2048,):
        raise ValueError("Unexpected embedding dimensions")

    if not np.isfinite(embedding).all():
        raise ValueError("Invalid embedding values")

    return embedding


acoustic_records = []
trill_records = []

for _, speaker in tqdm(
    speakers.iterrows(),
    total=len(speakers),
    desc="Processing speakers"
):
    code = speaker["SPEAKER_CODE"]
    diagnosis = speaker["DIAGNOSIS"]

    folder = ROOT / diagnosis / code

    acoustic_row = {}
    trill_row = {}

    for task in TASKS:
        acoustic_responses = []
        trill_responses = []

        for path in (folder / task).glob("*.json"):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            acoustic_responses.append(
                extract_acoustic(data)
            )

            trill_responses.append(
                extract_trill(data)
            )

        # Aggregate acoustic features within each task.
        if acoustic_responses:
            means = pd.DataFrame(
                acoustic_responses
            ).mean()

            for key, value in means.items():
                acoustic_row[f"{task}_{key}"] = value

        # Aggregate TRILL embeddings within each task.
        if trill_responses:
            means = np.mean(trill_responses, axis=0)

            for i, value in enumerate(means):
                trill_row[f"{task}_trill_{i}"] = value

    acoustic_records.append(acoustic_row)
    trill_records.append(trill_row)


# Construct feature matrices.
X_acoustic = pd.DataFrame(acoustic_records)
X_trill = pd.DataFrame(trill_records)

# Binary classification labels.
y = (speakers["DIAGNOSIS"] == "Parkinson").astype(int)

# Save the extracted datasets.
X_acoustic.to_pickle("X_acoustic.pkl")
X_trill.to_pickle("X_trill.pkl")

metadata = speakers.reset_index(drop=True)
metadata["label"] = y.to_numpy()
metadata.to_csv("metadata.csv", index=False)

print("\n===== DATASET DIMENSIONS =====")
print("Acoustic features:", X_acoustic.shape)
print("TRILL features:", X_trill.shape)
print("Labels:", y.shape)

print("\n===== CLASS DISTRIBUTION =====")
print(y.value_counts())

print("\n===== MISSING VALUES =====")
print("Acoustic:", X_acoustic.isna().sum().sum())
print("TRILL:", X_trill.isna().sum().sum())

print("\n===== LOW QUALITY RECORDINGS =====")
print(pd.crosstab(
    metadata["DIAGNOSIS"],
    metadata["LOW_QUALITY"]
))

print("\n===== FILTERED AGE DISTRIBUTION =====")
print(metadata.groupby("DIAGNOSIS")["AGE"].describe())

print("\n===== FILTERED SEX DISTRIBUTION =====")
print(pd.crosstab(
    metadata["DIAGNOSIS"],
    metadata["SEX"]
))

print("\nDataset saved successfully.")
