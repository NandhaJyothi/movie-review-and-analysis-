"""
analysis.py - CineMatch data analysis helpers.

This file loads the MovieLens data and calculates the statistics we show
in the notebook and in the Streamlit app:

    1. Most-rated genres
    2. Rating distribution
    3. Top 10 most-rated movies
    4. Top 10 most active users
    5. Average rating of each movie
    6. Number of ratings per movie

Every function takes pandas DataFrames in and gives a DataFrame (or Series)
out, so the same code works in the notebook AND in the web app.
"""

import os

import pandas as pd

# Folder that contains ratings.csv and movies.csv.
# os.path.dirname(__file__) = the folder this .py file lives in,
# so the path works no matter where you run Python from.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ---------------------------------------------------------------------------
# 1. LOADING THE DATA
# ---------------------------------------------------------------------------
def load_data(data_dir=DATA_DIR):
    """Read ratings.csv and movies.csv and return them as two DataFrames."""
    ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    movies = pd.read_csv(os.path.join(data_dir, "movies.csv"))

    # The year is written inside the title, e.g. "Toy Story (1995)".
    # str.extract() pulls out the 4 digits between brackets at the end.
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    movies["year"] = pd.to_numeric(movies["year"]).astype("Int64")

    # A cleaner title for movie cards: remove "(1995)" and turn
    # "Matrix, The" into "The Matrix".
    clean = movies["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
    clean = clean.str.replace(r"^(.*), (The|A|An)$", r"\2 \1", regex=True)
    movies["clean_title"] = clean

    return ratings, movies


def dataset_summary(ratings, movies):
    """Return the headline numbers of the dataset as a dictionary."""
    n_users = ratings["userId"].nunique()
    n_movies = ratings["movieId"].nunique()
    n_ratings = len(ratings)

    # Sparsity = how much of the user x movie table is EMPTY.
    # If every user rated every movie, sparsity would be 0 %.
    sparsity = 1 - n_ratings / (n_users * n_movies)

    return {
        "users": n_users,
        "movies_in_catalogue": len(movies),
        "movies_rated": n_movies,
        "ratings": n_ratings,
        "average_rating": round(float(ratings["rating"].mean()), 2),
        "sparsity_percent": round(float(sparsity) * 100, 2),
    }


# ---------------------------------------------------------------------------
# 2. GENRE ANALYSIS
# ---------------------------------------------------------------------------
def genre_counts(ratings, movies):
    """
    For each genre: how many ratings it received and how many movies it has.

    A movie can have several genres ("Action|Comedy"), so we:
      1. split the text on "|"  -> ["Action", "Comedy"]
      2. explode() the list     -> one row per genre
    """
    movie_genres = movies[["movieId", "genres"]].copy()
    movie_genres["genre"] = movie_genres["genres"].str.split("|")
    movie_genres = movie_genres.explode("genre")
    movie_genres = movie_genres[movie_genres["genre"] != "(no genres listed)"]

    # Join every rating with the genres of its movie.
    rated = ratings.merge(movie_genres, on="movieId")

    result = rated.groupby("genre").agg(
        num_ratings=("rating", "size"),
        avg_rating=("rating", "mean"),
    )
    result["num_movies"] = movie_genres.groupby("genre")["movieId"].nunique()
    result["avg_rating"] = result["avg_rating"].round(2)
    return result.sort_values("num_ratings", ascending=False).reset_index()


# ---------------------------------------------------------------------------
# 3. RATING DISTRIBUTION
# ---------------------------------------------------------------------------
def rating_distribution(ratings):
    """How many times each star value (0.5 ... 5.0) was given."""
    counts = ratings["rating"].value_counts().sort_index()
    return counts.rename_axis("rating").reset_index(name="count")


# ---------------------------------------------------------------------------
# 4. MOVIE STATISTICS (average rating + number of ratings)
# ---------------------------------------------------------------------------
def movie_stats(ratings, movies):
    """One row per movie: its title, genres, average rating and rating count."""
    stats = ratings.groupby("movieId").agg(
        avg_rating=("rating", "mean"),
        num_ratings=("rating", "size"),
    )
    stats["avg_rating"] = stats["avg_rating"].round(2)
    stats = stats.reset_index().merge(movies, on="movieId")
    return stats[["movieId", "title", "clean_title", "year", "genres",
                  "avg_rating", "num_ratings"]]


def most_rated_movies(stats, n=10):
    """The n movies that received the most ratings (= most popular)."""
    return stats.sort_values("num_ratings", ascending=False).head(n)


def top_rated_movies(stats, min_ratings=50, n=10):
    """
    The n movies with the highest average rating.

    We only consider movies with at least `min_ratings` ratings. Otherwise a
    movie rated 5.0 by ONE person would be "the best movie ever".
    """
    popular_enough = stats[stats["num_ratings"] >= min_ratings]
    return popular_enough.sort_values(
        ["avg_rating", "num_ratings"], ascending=False).head(n)


# ---------------------------------------------------------------------------
# 5. USER STATISTICS
# ---------------------------------------------------------------------------
def most_active_users(ratings, n=10):
    """The n users who rated the most movies."""
    users = ratings.groupby("userId").agg(
        num_ratings=("rating", "size"),
        avg_rating_given=("rating", "mean"),
    )
    users["avg_rating_given"] = users["avg_rating_given"].round(2)
    return users.sort_values("num_ratings", ascending=False).head(n).reset_index()


def ratings_per_user(ratings):
    """Number of ratings given by every user (used for a histogram)."""
    return ratings.groupby("userId").size().rename("num_ratings").reset_index()


def user_history(user_id, ratings, movies):
    """All movies a user has rated, best-rated first."""
    history = ratings[ratings["userId"] == user_id].merge(movies, on="movieId")
    history = history.sort_values(["rating", "timestamp"], ascending=False)
    return history[["movieId", "title", "clean_title", "year", "genres", "rating"]]


def user_favourite_genres(user_id, ratings, movies, n=5):
    """The genres a user rates most often, with their average score."""
    history = user_history(user_id, ratings, movies)
    history = history.assign(genre=history["genres"].str.split("|")).explode("genre")
    history = history[history["genre"] != "(no genres listed)"]
    fav = history.groupby("genre").agg(
        movies_rated=("rating", "size"),
        avg_rating=("rating", "mean"),
    )
    fav["avg_rating"] = fav["avg_rating"].round(2)
    return fav.sort_values("movies_rated", ascending=False).head(n).reset_index()


# ---------------------------------------------------------------------------
# Run this file directly (python analysis.py) to see a quick text report.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ratings, movies = load_data()
    print("Dataset summary:", dataset_summary(ratings, movies), "\n")
    print("Top genres:\n", genre_counts(ratings, movies).head(5), "\n")
    stats = movie_stats(ratings, movies)
    print("Most-rated movies:\n", most_rated_movies(stats, 5)[["title", "num_ratings"]], "\n")
    print("Top-rated movies:\n", top_rated_movies(stats, n=5)[["title", "avg_rating"]], "\n")
    print("Most active users:\n", most_active_users(ratings, 5))
