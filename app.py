
from flask import Flask, render_template, request
import joblib
import requests
import random

# ============================================
# FLASK APP
# ============================================

app = Flask(__name__)

# ============================================
# TMDB API
# ============================================

TMDB_API_KEY = "b83160451b1336efb7eb6417f99dc52a"

# ============================================
# LOAD MODEL
# ============================================

knn_model = joblib.load("knn_model.pkl")
user_movie_matrix = joblib.load("user_movie_matrix.pkl")

# ============================================
# GET MOVIE POSTER
# ============================================


def get_movie_poster(movie_name):

    try:

        url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={movie_name}"

        response = requests.get(url)

        data = response.json()

        if data["results"]:

            for movie in data["results"]:

                if movie.get("poster_path"):

                    return f"https://image.tmdb.org/t/p/w500{movie['poster_path']}"

        return "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?q=80&w=1200"

    except:

        return "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?q=80&w=1200"

# ============================================
# HOME
# ============================================


@app.route("/", methods=["GET", "POST"])
def home():

    # ============================================
    # SEARCH
    # ============================================

    search_query = ""

    if request.method == "POST":

        search_query = request.form.get("search")

    # ============================================
    # RANDOM USER
    # ============================================

    query_index = random.randint(
        0,
        user_movie_matrix.shape[0] - 1
    )

    # ============================================
    # KNN
    # ============================================

    distances, indices = knn_model.kneighbors(
        user_movie_matrix.iloc[[query_index]],
        n_neighbors=6
    )

    recommended_movies = []

    similar_users = indices.flatten()[1:]

    watched_movies = user_movie_matrix.iloc[query_index]

    watched_movies = watched_movies[
        watched_movies > 0
    ].index.tolist()

    # ============================================
    # REKOMENDASI
    # ============================================

    for user in similar_users:

        similar_user_movies = user_movie_matrix.iloc[user]

        for movie, rating in similar_user_movies.items():

            if movie not in watched_movies and rating >= 4:

                # FILTER SEARCH
                if search_query:

                    if search_query.lower() not in movie.lower():
                        continue

                recommended_movies.append(movie)

    # ============================================
    # HAPUS DUPLIKAT
    # ============================================

    recommended_movies = list(set(recommended_movies))

    # ============================================
    # POSTER MOVIES
    # ============================================

    movie_posters = []

    for movie in recommended_movies[:12]:

        movie_posters.append({

            "title": movie,

            "poster": get_movie_poster(movie),

            "match": random.randint(85, 99)

        })

    # ============================================
    # TRENDING MOVIES
    # ============================================

    trending_movies = [

        {
            "title": "Avengers Endgame",
            "poster": "https://image.tmdb.org/t/p/w500/or06FN3Dka5tukK1e9sl16pB3iy.jpg"
        },

        {
            "title": "Interstellar",
            "poster": "https://image.tmdb.org/t/p/w500/gEU2QniE6E77NI6lCU6MxlNBvIx.jpg"
        },

        {
            "title": "The Dark Knight",
            "poster": "https://image.tmdb.org/t/p/w500/qJ2tW6WMUDux911r6m7haRef0WH.jpg"
        },

        {
            "title": "Joker",
            "poster": "https://image.tmdb.org/t/p/w500/udDclJoHjfjb8Ekgsd4FDteOkCU.jpg"
        }

    ]

    # ============================================
    # RENDER
    # ============================================

    return render_template(

        "index.html",

        movies=movie_posters,

        trending=trending_movies

    )

# ============================================
# RUN APP
# ============================================


if __name__ == "__main__":

    app.run(debug=True)
