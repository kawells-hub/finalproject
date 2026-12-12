
import os
import json
import pandas as pd

DATASET_PATH = r"C:\Users\katie\Documents\bigdata\EWA-DB"

# 1. Read README
print("===== README.TXT =====")

readme_path = os.path.join(DATASET_PATH, "README.TXT")

with open(readme_path, "r", encoding="cp1252") as f:
    print(f.read()[:6000])


# 2. Inspect TSV files
for filename in ["FILES.TSV", "SPEAKERS.TSV"]:
    path = os.path.join(DATASET_PATH, filename)

    print(f"\n===== {filename} =====")

    df = pd.read_csv(path, sep="\t")

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print(df.head(5).to_string())


# 3. Inspect representative JSON files
categories = [
    "Alzheimer",
    "Alzheimer-Parkinson",
    "Healthy",
    "MCI",
    "Parkinson"
]

def summarize_json(obj, indent=0, max_depth=3):
    prefix = " " * indent

    if indent // 2 >= max_depth:
        print(prefix + "...")
        return

    if isinstance(obj, dict):
        for key, value in list(obj.items())[:15]:
            print(f"{prefix}{key}: {type(value).__name__}")

            if isinstance(value, (dict, list)):
                summarize_json(value, indent + 2, max_depth)

    elif isinstance(obj, list):
        print(f"{prefix}List length: {len(obj)}")

        if obj:
            summarize_json(obj[0], indent + 2, max_depth)


for category in categories:
    category_path = os.path.join(DATASET_PATH, category)

    participants = [
        p for p in os.listdir(category_path)
        if os.path.isdir(os.path.join(category_path, p))
    ]

    if not participants:
        continue

    participant_path = os.path.join(category_path, participants[0])

    # Try to find a JSON file in the naming task
    naming_path = os.path.join(participant_path, "naming")

    json_files = [
        f for f in os.listdir(naming_path)
        if f.endswith(".json")
    ]

    if not json_files:
        continue

    json_path = os.path.join(naming_path, json_files[0])

    print(f"\n===== {category}: {json_files[0]} =====")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summarize_json(data)
