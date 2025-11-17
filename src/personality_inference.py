#src/personality_inference.py

import pandas as pd
from tqdm import tqdm
from transformers import pipeline
import torch, os

INPUT_FILE = "data/interim/clean_wikipedia_bios.csv"
OUTPUT_FILE = "data/processed/personality_traits.csv"
MODEL_NAME = "facebook/bart-large-mnli"

device = 0 if torch.cuda.is_available() else -1
clf = pipeline("zero-shot-classification", model=MODEL_NAME, device=device)


TRAITS = {
    "openness": [
        "is imaginative and artistic",
        "is intellectually curious and enjoys abstract ideas",
        "values novelty and variety",
        "loves to explore and experience new things",
        "is creative and open-minded"
    ],
    "conscientiousness": [
        "is dependable and self-disciplined",
        "keeps things organized and completes tasks efficiently",
        "pays attention to detail and plans ahead",
        "is responsible and careful",
        "is goal-oriented and methodical"
    ],
    "extraversion": [
        "is outgoing and enthusiastic",
        "enjoys socializing and meeting new people",
        "is energetic and assertive",
        "feels comfortable being the center of attention",
        "is talkative and expressive"
    ],
    "agreeableness": [
        "is compassionate and sympathetic toward others",
        "is cooperative and trusting",
        "avoids conflict and values harmony",
        "is generous and kind",
        "shows empathy and understanding"
    ],
    "neuroticism": [
        "often feels anxious or insecure",
        "is easily upset or stressed",
        "experiences mood swings frequently",
        "feels worried about potential problems",
        "struggles to remain calm under pressure"
    ]
}


def infer_bigfive(text):
    if not isinstance(text, str) or len(text) < 40:
        return None
    try:
        labels = [f"The person {desc}." for lst in TRAITS.values() for desc in lst]
        result = clf(text[:1500], labels, multi_label=True)
        scores = dict(zip(result["labels"], result["scores"]))

        agg_scores = {}
        for trait, prompts in TRAITS.items():
            vals = [scores.get(f"The person {d}.", 0) for d in prompts]
            agg_scores[trait] = sum(vals) / len(prompts)
        total = sum(agg_scores.values())
        return {f"trait_{k}": v / total for k, v in agg_scores.items()}
    except Exception as e:
        print(f"⚠️ Error: {e}")
        return None

def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df = pd.read_csv(INPUT_FILE)
    tqdm.pandas(desc="Inferring Big Five (offline)")
    df["traits"] = df["clean_text"].progress_apply(infer_bigfive)
    trait_df = pd.json_normalize(df["traits"])
    df = pd.concat([df, trait_df], axis=1)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Saved offline Big-Five estimates to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
