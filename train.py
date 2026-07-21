"""
train.py
--------
This script prepares the dataset, builds the TF-IDF representation of
song lyrics, trains a NearestNeighbors model, and saves everything to
disk as pickle files.

This is meant to be run ONCE (or whenever the dataset changes).
The Streamlit app (app.py) only loads the pickle files created here -
it never retrains the model.

Run with:
    python train.py
"""

import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from utils import preprocess

# ---------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------
DATASET_PATH = "spotify_millsongdata.csv"
SAMPLE_SIZE = 5000          # Number of songs to keep for a fast, lightweight demo
RANDOM_STATE = 42           # Ensures the same sample is picked every time we retrain
TFIDF_MAX_FEATURES = 5000
N_NEIGHBORS = 6              # 1 for the song itself + 5 actual recommendations


def load_data(path):
    """
    Loads the raw dataset from a CSV file.

    Args:
        path (str): Path to the CSV file.

    Returns:
        pandas.DataFrame: Raw dataset.
    """
    try:
        df = pd.read_csv(path)
        print(f"Dataset loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Could not find '{path}'. Make sure the CSV file is in the "
            "same folder as train.py."
        )
    except Exception as error:
        raise Exception(f"Error loading dataset: {error}")


def clean_data(df):
    """
    Cleans the raw dataset by keeping only the required columns,
    dropping nulls, removing duplicate songs, and sampling a subset
    for faster processing.

    Args:
        df (pandas.DataFrame): Raw dataset.

    Returns:
        pandas.DataFrame: Cleaned and sampled dataset.
    """
    # Keep only the columns we actually need
    df = df[["artist", "song", "text"]]

    # Drop rows with missing values in any of these columns
    df = df.dropna(subset=["artist", "song", "text"])

    # Remove duplicate songs (same song name appearing more than once)
    df = df.drop_duplicates(subset=["song"])

    # Reset index after dropping rows so indices stay sequential
    df = df.reset_index(drop=True)

    # Sample a subset of songs to keep the project fast and lightweight.
    # If the dataset has fewer rows than SAMPLE_SIZE, just use all of them.
    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)

    # Reset index again after sampling
    df = df.reset_index(drop=True)

    print(f"Data cleaned. Final shape: {df.shape}")
    return df


def build_tfidf_matrix(cleaned_lyrics):
    """
    Converts cleaned lyric text into TF-IDF vectors.

    Args:
        cleaned_lyrics (pandas.Series): Preprocessed lyric text for each song.

    Returns:
        tuple: (tfidf_vectorizer, tfidf_matrix)
    """
    # max_features limits vocabulary size to the top N most frequent terms,
    # which keeps the matrix small and the app fast.
    tfidf_vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        stop_words="english",
    )

    tfidf_matrix = tfidf_vectorizer.fit_transform(cleaned_lyrics)
    print(f"TF-IDF matrix built. Shape: {tfidf_matrix.shape}")

    return tfidf_vectorizer, tfidf_matrix


def train_nearest_neighbors(tfidf_matrix):
    """
    Trains a NearestNeighbors model on the TF-IDF matrix using cosine
    distance. We use kneighbors() at inference time instead of computing
    a full cosine_similarity matrix, since that would be O(n^2) in both
    time and memory.

    Args:
        tfidf_matrix (scipy.sparse matrix): TF-IDF vectors for all songs.

    Returns:
        sklearn.neighbors.NearestNeighbors: Trained model.
    """
    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=N_NEIGHBORS,
    )

    model.fit(tfidf_matrix)
    print("NearestNeighbors model trained successfully.")

    return model


def save_pickle(obj, filename):
    """
    Saves a Python object to disk using pickle.

    Args:
        obj: The object to save (DataFrame, model, etc.).
        filename (str): Output filename.
    """
    try:
        with open(filename, "wb") as file:
            pickle.dump(obj, file)
        print(f"Saved '{filename}' successfully.")
    except Exception as error:
        print(f"Error saving '{filename}': {error}")


def main():
    """
    Runs the full training pipeline:
    load -> clean -> preprocess -> vectorize -> train -> save
    """
    # Step 1: Load the raw dataset
    df = load_data(DATASET_PATH)

    # Step 2: Clean the dataset (drop nulls, remove duplicates, sample)
    df = clean_data(df)

    # Step 3: Preprocess lyrics (lowercase, tokenize, remove stopwords, stem)
    print("Preprocessing lyrics... this may take a minute.")
    df["cleaned_text"] = df["text"].apply(preprocess)

    # Step 4: Build TF-IDF vectors from the cleaned lyrics
    tfidf_vectorizer, tfidf_matrix = build_tfidf_matrix(df["cleaned_text"])

    # Step 5: Train the NearestNeighbors model
    neighbors_model = train_nearest_neighbors(tfidf_matrix)

    # Step 6: Save the DataFrame, TF-IDF matrix (via vectorizer + matrix),
    # and trained model to disk.
    # We save the DataFrame without the heavy 'text' and 'cleaned_text'
    # columns to keep df.pkl small, but keep 'artist' and 'song' for lookup.
    df_to_save = df[["artist", "song"]]

    save_pickle(df_to_save, "df.pkl")
    save_pickle(tfidf_matrix, "tfidf.pkl")
    save_pickle(neighbors_model, "neighbors.pkl")

    print("\nTraining complete! All pickle files have been created.")


if __name__ == "__main__":
    main()
