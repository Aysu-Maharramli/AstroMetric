import pandas as pd

wiki = pd.read_csv("data/interim/clean_wikipedia_bios.csv").reset_index(drop=True)
traits = pd.read_csv("data/processed/personality_traits_final.csv").reset_index(drop=True)

assert len(wiki) == len(traits), "Mismatch between wiki and traits rows"

combined = pd.concat([wiki, traits], axis=1)

astro = pd.read_json("data/raw/astro_people.json")
merged = combined.merge(astro, left_on="name", right_on="Name", how="left")

merged = merged.drop(columns=[
    "Name",       # duplicate of wiki.name
    "Gender",     # duplicate of wiki.gender
    "BirthTime",  # duplicate of birth_info
    "Notes"       # duplicate of rodden
], errors="ignore")

merged.to_csv("data/processed/astrometric_merged.csv", index=False)
print(f"Merged dataset saved with {len(merged)} records and {merged.shape[1]} columns")
