import pandas as pd
import joblib
from sklearn.neighbors import NearestNeighbors

# =========================
# LOAD DATASET RATING
# =========================

ratings = pd.read_csv(
    'dataset/u.data',
    sep='\t',
    names=['user_id', 'movie_id', 'rating', 'timestamp']
)

print("DATA RATING")
print(ratings.head())


# =========================
# LOAD DATASET MOVIE
# =========================

movies = pd.read_csv(
    'dataset/u.item',
    sep='|',
    encoding='latin-1',
    header=None,
    usecols=[0, 1],
    names=['movie_id', 'title']
)

print("\nDATA MOVIE")
print(movies.head())


# =========================
# GABUNGKAN DATA
# =========================

movie_data = pd.merge(ratings, movies, on='movie_id')

print("\nDATA GABUNGAN")
print(movie_data.head())

# =========================
# MEMBUAT USER-MOVIE MATRIX
# =========================

user_movie_matrix = movie_data.pivot_table(
    index='user_id',
    columns='title',
    values='rating'
)

# Ganti NaN jadi 0
user_movie_matrix = user_movie_matrix.fillna(0)

print("\nUSER MOVIE MATRIX")
print(user_movie_matrix.head())

# =========================
# MODEL KNN
# =========================

knn_model = NearestNeighbors(
    metric='cosine',
    algorithm='brute',
    n_neighbors=5
)

# Training model
knn_model.fit(user_movie_matrix)

print("\nMODEL KNN BERHASIL DITRAINING")

# =========================
# TEST REKOMENDASI
# =========================

query_index = 0

distances, indices = knn_model.kneighbors(
    user_movie_matrix.iloc[query_index, :].values.reshape(1, -1),
    n_neighbors=6
)

print("\nREKOMENDASI USER MIRIP")

for i in range(1, len(distances.flatten())):
    print(
        f"{i}: User {user_movie_matrix.index[indices.flatten()[i]]} "
        f"dengan similarity {1 - distances.flatten()[i]:.2f}"
    )
    # =========================
# REKOMENDASI FILM
# =========================

recommended_movies = []

# Ambil user yang mirip
similar_users = indices.flatten()[1:]

# Film yang sudah ditonton user awal
watched_movies = user_movie_matrix.iloc[query_index]

watched_movies = watched_movies[watched_movies > 0].index.tolist()

# Cari film dari user mirip
for user in similar_users:

    similar_user_movies = user_movie_matrix.iloc[user]

    for movie, rating in similar_user_movies.items():

        # Jika film belum ditonton user awal
        if movie not in watched_movies and rating >= 4:

            recommended_movies.append(movie)

# Hapus duplikat
recommended_movies = list(set(recommended_movies))

print("\nFILM YANG DIREKOMENDASIKAN:\n")

for movie in recommended_movies[:10]:
    print(movie)

    # =========================
# SIMPAN MODEL
# =========================

joblib.dump(knn_model, 'knn_model.pkl')
joblib.dump(user_movie_matrix, 'user_movie_matrix.pkl')

print("\nMODEL BERHASIL DISIMPAN")
