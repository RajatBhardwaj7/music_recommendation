"""
utils.py
--------
Helper functions used across the Music Recommendation System.

This file contains three main functions:
1. preprocess()       -> cleans and stems raw song lyrics
2. get_album_cover()  -> fetches album artwork using the iTunes Search API
3. recommend()        -> returns the top 5 similar songs using a trained
                         NearestNeighbors model

Keeping these functions in a separate file keeps app.py short and makes
the logic easy to test and explain independently.
"""

import re
import requests
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize

# Download required NLTK data (only runs once, cached after first download)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# Initialize the stemmer once so we don't recreate it on every call
stemmer = PorterStemmer()

# Load the English stopword list once (avoids re-fetching on every call)
STOPWORDS = set(stopwords.words("english"))

# Default placeholder image used when iTunes has no artwork for a song
DEFAULT_PLACEHOLDER_IMAGE = "https://placehold.co/300x300?text=No+Image"


def preprocess(text):
    """
    Cleans and normalizes raw lyric text so it can be converted into
    TF-IDF vectors.

    Steps:
        1. Lowercase the text
        2. Remove non-alphabetic characters
        3. Tokenize into words
        4. Remove English stopwords
        5. Apply Porter stemming to each word
        6. Join the cleaned tokens back into a single string

    Args:
        text (str): Raw lyric text for a single song.

    Returns:
        str: Cleaned and stemmed text, ready for vectorization.
    """
    try:
        # Step 1: Lowercase everything for consistency
        text = text.lower()

        # Step 2: Remove punctuation/numbers, keep only letters and spaces
        text = re.sub(r"[^a-z\s]", " ", text)

        # Step 3: Tokenize the cleaned text into individual words
        tokens = word_tokenize(text)

        # Step 4 & 5: Remove stopwords, then stem each remaining word
        cleaned_tokens = [
            stemmer.stem(word) for word in tokens if word not in STOPWORDS
        ]

        # Step 6: Join tokens back into a single cleaned string
        cleaned_text = " ".join(cleaned_tokens)

        return cleaned_text

    except Exception as error:
        # If preprocessing fails for any reason, return an empty string
        # instead of crashing the whole pipeline
        print(f"[preprocess] Error while cleaning text: {error}")
        return ""


def get_album_cover(song_name, artist_name):
    """
    Fetches the album artwork URL for a given song using Apple's free
    iTunes Search API (no API key required).

    Args:
        song_name (str): Name of the song.
        artist_name (str): Name of the artist.

    Returns:
        str: URL of the album artwork, or a default placeholder image
             if the artwork cannot be found.
    """
    try:
        # Build the search query using song + artist name
        search_term = f"{song_name} {artist_name}"

        # iTunes Search API endpoint
        url = "https://itunes.apple.com/search"
        params = {
            "term": search_term,
            "entity": "song",
            "limit": 1,
        }

        # Make the GET request with a short timeout so the app never hangs
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()

        data = response.json()

        # Check if any results were returned
        if data.get("resultCount", 0) > 0:
            artwork_url = data["results"][0].get("artworkUrl100")

            if artwork_url:
                # iTunes returns a small 100x100 image by default.
                # We can request a larger 300x300 version by replacing
                # the size in the URL string.
                artwork_url = artwork_url.replace("100x100bb", "300x300bb")
                return artwork_url

        # No artwork found, fall back to placeholder
        return DEFAULT_PLACEHOLDER_IMAGE

    except Exception as error:
        # Any network or parsing error should not crash the app
        print(f"[get_album_cover] Error fetching album cover: {error}")
        return DEFAULT_PLACEHOLDER_IMAGE


def recommend(song_name, df, neighbors_model, tfidf_matrix):
    """
    Finds the top 5 songs most similar to the given song using a
    pre-trained NearestNeighbors model.

    Args:
        song_name (str): The song selected by the user.
        df (pandas.DataFrame): DataFrame containing 'artist' and 'song' columns.
        neighbors_model (sklearn.neighbors.NearestNeighbors): Trained model.
        tfidf_matrix (scipy.sparse matrix): TF-IDF vectors for all songs.

    Returns:
        list[dict]: A list of 5 dictionaries, each containing
                     'song', 'artist', and 'image' keys.
    """
    try:
        # Find the index of the selected song in the DataFrame
        song_index = df[df["song"] == song_name].index[0]

        # Get the TF-IDF vector for the selected song
        song_vector = tfidf_matrix[song_index]

        # Find the 6 nearest neighbors (the first one will be the song itself)
        distances, indices = neighbors_model.kneighbors(
            song_vector, n_neighbors=6
        )

        recommendations = []

        # Skip the first index (index 0) since it is the song itself
        for idx in indices[0][1:]:
            recommended_song = df.iloc[idx]["song"]
            recommended_artist = df.iloc[idx]["artist"]

            # Fetch the album cover for this recommended song
            album_image = get_album_cover(recommended_song, recommended_artist)

            recommendations.append(
                {
                    "song": recommended_song,
                    "artist": recommended_artist,
                    "image": album_image,
                }
            )

        return recommendations

    except IndexError:
        # Song not found in the DataFrame
        print(f"[recommend] Song '{song_name}' not found in dataset.")
        return []

    except Exception as error:
        print(f"[recommend] Error generating recommendations: {error}")
        return []
