import pandas as pd
from tqdm import tqdm
import wikipediaapi
import time
import os

# ------------------------
# CONFIG
# ------------------------
INPUT_FILE = "data/raw/astro_people.json"        # <- update if different filename
OUTPUT_FILE = "data/external/wikipedia_bios.csv"
LANG = "en"

# ------------------------
# WIKIPEDIA SETUP
# ------------------------
USER_AGENT = "AstroMetricResearchBot/1.0 (https://github.com/aysum2; contact: aysu@uiuc.edu)"
wiki = wikipediaapi.Wikipedia(language=LANG, user_agent=USER_AGENT)

def fetch_wikipedia_text(name):
    """Fetch the main Wikipedia text for a given name."""
    try:
        page = wiki.page(name)
        if not page.exists():
            return None
        # return only the summary to keep it concise
        return page.summary
    except Exception as e:
        print(f"⚠️  Error fetching {name}: {e}")
        return None

# ------------------------
# MAIN PIPELINE
# ------------------------
def main():
    # ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    df = pd.read_json(INPUT_FILE) if INPUT_FILE.endswith(".json") else pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} records.")

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        name = row["Name"]
        text = fetch_wikipedia_text(name)
        if text:
            results.append({
                "name": name,
                "gender": row.get("Gender", None),
                "birth_info": row.get("BirthTime", None),
                "rodden": row.get("Notes", None),
                "wiki_text": text
            })
        # polite pause to avoid rate-limit
        time.sleep(0.3)

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Saved {len(out_df)} bios to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
