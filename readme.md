# 🎵 Music Recommendation System

A content-based music recommender that suggests similar songs based on lyrics. Pick a song you like, and it finds 5 others with similar lyrical content — complete with album art pulled live from iTunes.

---

## What it does

Type in a song, hit Recommend, and get back 5 lyrically similar tracks with cover art, song name, and artist.

It works by comparing the actual text of the lyrics, so it doesn't need any user listening history or ratings to make recommendations.

---

## How it works

1. Clean the data — drop nulls, remove duplicate songs, sample ~5000 tracks so things stay fast
2. Preprocess lyrics — lowercase, tokenize, strip stopwords, and stem with NLTK's PorterStemmer
3. Vectorize — convert cleaned lyrics into TF-IDF vectors (scikit-learn)
4. Find neighbors — use NearestNeighbors with cosine distance to find similar songs
5. Fetch album art — query Apple's iTunes Search API for cover images
6. Serve it up — a lightweight Streamlit app for the UI

I used NearestNeighbors.kneighbors() instead of computing a full cosine similarity matrix — it only computes the top-k closest songs per query instead of comparing every song to every other song, so it stays fast even as the dataset grows.

---

## Tech stack

- Python
- Pandas — data cleaning
- NLTK — tokenization, stopword removal, stemming
- scikit-learn — TF-IDF vectorization + NearestNeighbors
- Streamlit — front-end
- Requests — iTunes API calls
- Pickle — model persistence

---

## Project structure

Music_Recommender_System/
├── train.py              # cleans data, builds TF-IDF, trains the model, saves pickles
├── app.py                 # Streamlit UI — loads pickles, shows recommendations
├── utils.py                # preprocess(), get_album_cover(), recommend()
├── requirements.txt
├── README.md
├── spotify_millsongdata.csv   # dataset (not included, see below)
├── df.pkl
├── tfidf.pkl
└── neighbors.pkl

---

## Getting it running

1. Clone the repo
   git clone https://github.com/<your-username></your>/Music_Recommender_System.git
   cd Music_Recommender_System
2. Set up a virtual environment
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
3. Install dependencies
   pip install -r requirements.txt
4. Add the dataset
   Grab spotify_millsongdata.csv from Kaggle and drop it into the project root.
5. Train the model
   python train.py

This builds df.pkl, tfidf.pkl, and neighbors.pkl.

6. Run the app
   streamlit run app.py

---
