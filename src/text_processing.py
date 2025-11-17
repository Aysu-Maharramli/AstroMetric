import pandas as pd
import re
import os
from tqdm import tqdm
import nltk

# download nltk resources (only first run)
nltk.download("punkt")
nltk.download("wordnet")
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ------------------------
# CONFIG
# ------------------------
INPUT_FILE = "data/external/wikipedia_bios.csv"
OUTPUT_FILE = "data/interim/clean_wikipedia_bios.csv"

# ------------------------
# CLEANING UTILITIES
# ------------------------
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """Cleans Wikipedia text by removing irrelevant sections, noise, and symbols."""
    if not isinstance(text, str):
        return ""

    # remove sections starting with headers like "Filmography", "References", etc.
    text = re.split(r"(?i)(filmography|awards|references|external links|sources|categories)", text)[0]

    # remove URLs, brackets, HTML entities
    text = re.sub(r"http\S+|www\S+|<.*?>|\[.*?\]", " ", text)

    # remove non-letter characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # lowercase
    text = text.lower()

    # tokenize and lemmatize
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(tok) for tok in tokens if len(tok) > 2]

    return " ".join(tokens)

# ------------------------
# MAIN PIPELINE
# ------------------------
def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} records from {INPUT_FILE}")

    tqdm.pandas(desc="Cleaning bios")
    df["clean_text"] = df["wiki_text"].progress_apply(clean_text)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Cleaned text saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
