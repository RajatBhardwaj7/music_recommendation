"""
app.py
------
Streamlit front-end for the Music Recommendation System.

This file ONLY handles the UI. All preprocessing, training, and helper
logic lives in utils.py / train.py. This file simply:
    1. Loads the pre-trained pickle files
    2. Displays a dropdown of songs
    3. Shows 5 recommendations (with album art) when the user clicks a button

Run with:
    streamlit run app.py
"""

import pickle
import streamlit as st

from utils import recommend

# ---------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------
# This MUST be the very first Streamlit command in the script -
# it cannot come after any other st.* call (including st.error/st.stop
# inside a try/except), or Streamlit will raise
# StreamlitSetPageConfigMustBeFirstCommandError.
st.set_page_config(page_title="Music Recommender", page_icon="🎵")

# ---------------------------------------------------------------------
# CACHED LOADERS
# ---------------------------------------------------------------------
# @st.cache_resource is used for objects that shouldn't be re-created
# on every rerun (models, DataFrames, matrices). This makes the app
# load instantly after the first run.


@st.cache_resource
def load_pickle_file(filename):
    """Loads a single pickle file from disk."""
    with open(filename, "rb") as file:
        return pickle.load(file)


@st.cache_resource
def load_all_resources():
    """Loads the DataFrame, TF-IDF matrix, and NearestNeighbors model."""
    df = load_pickle_file("df.pkl")
    tfidf_matrix = load_pickle_file("tfidf.pkl")
    neighbors_model = load_pickle_file("neighbors.pkl")
    return df, tfidf_matrix, neighbors_model


# ---------------------------------------------------------------------
# LOAD RESOURCES
# ---------------------------------------------------------------------
try:
    song_df, tfidf_matrix, neighbors_model = load_all_resources()
except FileNotFoundError:
    st.error(
        "Pickle files not found. Please run 'python train.py' first "
        "to generate df.pkl, tfidf.pkl, and neighbors.pkl."
    )
    st.stop()

# ---------------------------------------------------------------------
# TITLE
# ---------------------------------------------------------------------
st.title("🎵 Music Recommendation System")
st.write("Select a song you like, and get 5 similar songs based on lyrics!")

# ---------------------------------------------------------------------
# SONG SELECTION DROPDOWN
# ---------------------------------------------------------------------
song_list = sorted(song_df["song"].unique())
selected_song = st.selectbox("Choose a song:", song_list)

# ---------------------------------------------------------------------
# RECOMMEND BUTTON
# ---------------------------------------------------------------------
if st.button("Recommend"):
    with st.spinner("Finding similar songs..."):
        recommendations = recommend(
            selected_song, song_df, neighbors_model, tfidf_matrix
        )

    if not recommendations:
        st.warning("No recommendations could be generated for this song.")
    else:
        st.subheader("Recommended Songs")

        # Display recommendations in 5 equal-width columns
        columns = st.columns(5)

        for column, rec in zip(columns, recommendations):
            with column:
                st.image(rec["image"], use_container_width=True)
                st.markdown(f"**{rec['song']}**")
                st.caption(rec["artist"])