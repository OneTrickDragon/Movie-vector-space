import pandas as pd
from pathlib import Path
import ast

# Point this to wherever you unzipped the Kaggle dataset
DATA_DIR = Path("data/tmdb5000")

movies_path = DATA_DIR / "tmdb_5000_movies.csv"
credits_path = DATA_DIR / "tmdb_5000_credits.csv"

# --- Load CSVs ---

movies_df = pd.read_csv(movies_path)
credits_df = pd.read_csv(credits_path)

print("Movies shape:", movies_df.shape)
print("Credits shape:", credits_df.shape)

# --- Basic merge: add cast/crew onto movies ---

# credits_df has a "movie_id" column that matches "id" in movies_df
credits_df = credits_df.rename(columns={"movie_id": "id"})

full_df = movies_df.merge(credits_df, on="id", how="left")

# --- Optional: parse JSON-like columns into Python objects ---

json_like_cols = ["genres", "keywords", "production_companies",
                  "production_countries", "spoken_languages", "cast", "crew"]

for col in json_like_cols:
    if col in full_df.columns:
        full_df[col] = full_df[col].apply(
            lambda x: [] if pd.isna(x) else ast.literal_eval(x)
        )

# --- Keep a slimmer view for embeddings (title + overview + some metadata) ---

embed_df = full_df[[
    "id",
    "title",
    "original_title",
    "overview",
    "genres",
    "keywords",
    "vote_average",
    "vote_count",
    "popularity",
    "release_date"
]].copy()

# Drop rows with missing or empty overviews since we want text
embed_df = embed_df[embed_df["overview"].notna() & (embed_df["overview"].str.strip() != "")]

print("Embedable movies:", embed_df.shape[0])
print(embed_df.head(3)[["title", "overview"]])
