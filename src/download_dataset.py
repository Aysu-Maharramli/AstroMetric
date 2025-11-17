from datasets import load_dataset
import pandas as pd
import os

# ----------------------------
# Config
# ----------------------------
DATA_PATH = "data/raw/astro_people.json"

# Create directory if needed
os.makedirs("data/raw", exist_ok=True)

# ----------------------------
# Load the dataset
# ----------------------------
print("📥 Downloading dataset from Hugging Face...")
ds = load_dataset("vedastro-org/15000-Famous-People-Birth-Date-Location")
df = ds["train"].to_pandas()

# ----------------------------
# Save as JSON (for consistency)
# ----------------------------
df.to_json(DATA_PATH, orient="records", indent=2)
print(f"✅ Saved {len(df)} records to {DATA_PATH}")
