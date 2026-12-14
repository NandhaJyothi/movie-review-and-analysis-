"""
recommender.py - CineMatch recommendation engine.

Contents
--------
  PART 1  Prepare the data      (filter movies, build the user x movie table)
  PART 2  Cosine similarity     (between users, and between movies)
  PART 3  User-based CF         ("people like you loved this movie")
  PART 4  Item-based CF         ("this movie is like movies you loved")
  PART 5  Top-5 recommendations
  PART 6  Evaluation            (train/test split, RMSE and MAE)

CF = Collaborative Filtering: recommending from the ratings of MANY users
working together ("collaborating"), without looking at plot or actors.

Both methods use the same prediction idea:

    predicted rating = the user's average rating
                       + a weighted adjustment from similar users / movies

The "model" is a plain Python dictionary holding the tables we need.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# Settings (you can change these and see what happens)
MIN_MOVIE_RATINGS = 10   # ignore movies with fewer ratings (too little data)
NUM_NEIGHBOURS = 30      # how many similar users/movies to use (the "k")
MIN_SUPPORT = 3          # a recommendation needs at least this many neighbours


# =============================================================================
# PART 1 - PREPARE THE DATA
# =============================================================================
def filter_popular_movies(ratings, min_ratings=MIN_MOVIE_RATINGS):
    """Keep only ratings of movies that were rated at least `min_ratings` times.

    A movie rated by 1-2 people has no reliable "rating pattern", so it would
    produce noisy similarities. This also makes the tables much smaller.
    """
    counts = ratings["movieId"].value_counts()
    popular_ids = counts[counts >= min_ratings].index
    return ratings[ratings["movieId"].isin(popular_ids)]


def build_rating_matrix(ratings):
    """Turn the long ratings list into a USER x MOVIE table.

        ratings.csv rows           ->      rating matrix
        user movie rating                  movie:  1    2    3
        1    1     4.0                     user 1  4.0  NaN  5.0
        1    3     5.0                     user 2  NaN  3.0  NaN
        2    2     3.0

    NaN ("Not a Number") means "this user has not rated this movie".
    """
    return ratings.pivot(index="userId", columns="movieId", values="rating")


def center_ratings(matrix):
    """Subtract each user's average rating from their ratings.

    Some users are generous (everything gets 4-5 stars), others are strict.
    After centering, +1.0 means "liked it more than usual" for EVERYONE,
    which makes users comparable.
    """
    user_means = matrix.mean(axis=1)              # average of each row
    centered = matrix.sub(user_means, axis=0)     # row - its average
    return centered, user_means


# =============================================================================
# PART 2 - COSINE SIMILARITY
# =============================================================================
#   cos(A, B) = (A . B) / (|A| * |B|)
#   A . B  = sum of A[i] * B[i]           ("dot product")
#   |A|    = sqrt(sum of A[i]^2)          ("length" of the vector)
#   Result: +1 = same taste, 0 = unrelated, -1 = opposite taste.
#
# Unrated movies are filled with 0 (= "neutral", because the ratings are
# centered), so they do not push the similarity up or down.
def compute_user_similarity(centered):
    """Similarity between every pair of users (users x users table)."""
    sim = cosine_similarity(centered.fillna(0))
    return pd.DataFrame(sim, index=centered.index, columns=centered.index)


def compute_item_similarity(centered):
    """Similarity between every pair of movies (movies x movies table).

    Same maths as for users, we just flip (transpose, .T) the table so that
    each ROW is a movie and each column is a user.
    """
    sim = cosine_similarity(centered.fillna(0).T)
    return pd.DataFrame(sim, index=centered.columns, columns=centered.columns)


def train_model(ratings, min_movie_ratings=MIN_MOVIE_RATINGS):
    """'Training' = building all the tables we need, from the given ratings."""
    ratings = filter_popular_movies(ratings, min_movie_ratings)
    matrix = build_rating_matrix(ratings)
    centered, user_means = center_ratings(matrix)
    return {
        "matrix": matrix,                 # real ratings (NaN = not rated)
        "centered": centered,             # ratings minus user average
        "user_means": user_means,         # average rating of each user
        "user_sim": compute_user_similarity(centered),
        "item_sim": compute_item_similarity(centered),
    }


def keep_top_k(similarities, k, axis):
    """Set every similarity to 0 except the k biggest along `axis`.

    np.partition puts the k largest values at the end without fully sorting
    (fast). The k-th largest value becomes our cut-off.
    """
    if similarities.shape[axis] <= k:
        return similarities
    cutoff = np.take(np.partition(similarities, -k, axis=axis), [-k], axis=axis)
    return np.where(similarities >= cutoff, similarities, 0.0)


# =============================================================================
# PART 3 - USER-BASED COLLABORATIVE FILTERING
# =============================================================================
def predict_user_based(user_id, model, k=NUM_NEIGHBOURS):
    """Predict user_id's rating for EVERY movie, using similar users.

    For one movie m:
        prediction = user's average
                     + sum(similarity(u, v) * centered rating of v for m)
                       ---------------------------------------------------
                       sum(similarity(u, v))
    over the k most similar users v who rated m.

    Returns a DataFrame indexed by movieId with columns:
        predicted_rating  - the predicted stars
        support           - how many neighbours were used (more = more reliable)
    """
    centered = model["centered"]

    # 1. Similarity of this user to every other user.
    sims = model["user_sim"].loc[user_id].to_numpy().copy()
    sims[centered.index.get_loc(user_id)] = 0     # ignore yourself
    sims[sims < 0] = 0                            # only like-minded users

    # 2. Grid (users x movies): the neighbour's similarity where they rated
    #    the movie, otherwise 0. sims[:, None] turns the list into a column.
    ratings = centered.to_numpy()
    has_rated = ~np.isnan(ratings)
    weights = np.where(has_rated, sims[:, None], 0.0)

    # 3. For each movie keep only the k most similar users who rated it.
    weights = keep_top_k(weights, k, axis=0)

    # 4. Weighted average of the neighbours' centered ratings.
    numerator = (weights * np.nan_to_num(ratings)).sum(axis=0)
    denominator = weights.sum(axis=0)
    adjustment = np.divide(numerator, denominator,
                           out=np.zeros_like(numerator), where=denominator > 0)

    predicted = np.clip(model["user_means"][user_id] + adjustment, 0.5, 5.0)
    return pd.DataFrame({"predicted_rating": predicted,
                         "support": (weights > 0).sum(axis=0)},
                        index=centered.columns)


# =============================================================================
# PART 4 - ITEM-BASED COLLABORATIVE FILTERING
# =============================================================================
def predict_item_based(user_id, model, k=NUM_NEIGHBOURS):
    """Predict user_id's rating for EVERY movie, using similar movies.

    For one movie m:
        prediction = user's average
                     + sum(similarity(m, j) * user's centered rating of j)
                       ----------------------------------------------------
                       sum(similarity(m, j))
    over the k movies j that the user rated and that are most similar to m.
    """
    user_centered = model["centered"].loc[user_id].dropna()  # movies user rated

    # 1. Similarity of every movie (rows) to each movie the user rated (cols).
    sims = model["item_sim"][user_centered.index].to_numpy()
    sims = np.where(sims > 0, sims, 0.0)                     # positive only

    # 2. For each movie keep only the k most similar rated movies.
    sims = keep_top_k(sims, k, axis=1)

    # 3. Weighted average of the user's own centered ratings.
    numerator = sims @ user_centered.to_numpy()   # @ = matrix multiplication
    denominator = sims.sum(axis=1)
    adjustment = np.divide(numerator, denominator,
                           out=np.zeros_like(numerator), where=denominator > 0)

    predicted = np.clip(model["user_means"][user_id] + adjustment, 0.5, 5.0)
    return pd.DataFrame({"predicted_rating": predicted,
                         "support": (sims > 0).sum(axis=1)},
                        index=model["item_sim"].index)


# =============================================================================
# PART 5 - TOP-N RECOMMENDATIONS
# =============================================================================
METHODS = {
    "User-Based": predict_user_based,
    "Item-Based": predict_item_based,
}


def recommend_movies(user_id, model, movies, method="User-Based", n=5):
    """Return the top-n movies the user has NOT rated, with a reason for each."""
    if user_id not in model["matrix"].index:
        raise ValueError(f"User {user_id} is not in the dataset.")

    predictions = METHODS[method](user_id, model)

    # Remove movies the user already rated, and unreliable predictions.
    already_rated = model["matrix"].loc[user_id].dropna().index
    predictions = predictions.drop(already_rated)
    predictions = predictions[predictions["support"] >= MIN_SUPPORT]

    top = predictions.sort_values(["predicted_rating", "support"],
                                  ascending=False).head(n)
    top = top.reset_index().merge(movies, on="movieId")
    top["predicted_rating"] = top["predicted_rating"].round(2)
    top["method"] = method
    top["reason"] = [explain_recommendation(user_id, m, model, method, movies)
                     for m in top["movieId"]]
    return top[["movieId", "title", "clean_title", "year", "genres",
                "predicted_rating", "support", "method", "reason"]]


def explain_recommendation(user_id, movie_id, model, method, movies):
    """A short, human-readable 'why' for a recommendation."""
    if method == "User-Based":
        sims = model["user_sim"].loc[user_id].drop(user_id)
        fans = model["matrix"][movie_id]
        fans = fans[fans >= 4].index                       # users who loved it
        similar_fans = sims[sims.index.isin(fans) & (sims > 0)]
        return f"{len(similar_fans)} users with similar taste rated it 4+ stars"

    # Item-based: the movie the user liked that is most similar to this one.
    liked = model["matrix"].loc[user_id]
    liked = liked[liked >= 4].index
    if len(liked) == 0:
        return "Similar to movies you rated"
    best = model["item_sim"].loc[movie_id, liked].idxmax()
    title = movies.loc[movies["movieId"] == best, "clean_title"].iloc[0]
    return f"Because you liked {title}"


def similar_movies(movie_id, model, movies, n=5):
    """The n movies whose rating pattern is closest to movie_id."""
    sims = model["item_sim"][movie_id].drop(movie_id)
    top = sims.sort_values(ascending=False).head(n)
    result = top.rename("similarity").reset_index().merge(movies, on="movieId")
    result["similarity"] = result["similarity"].round(3)
    return result


def similar_users(user_id, model, n=5):
    """The n users whose taste is closest to user_id."""
    sims = model["user_sim"].loc[user_id].drop(user_id)
    return sims.sort_values(ascending=False).head(n).round(3)


# =============================================================================
# PART 6 - EVALUATION (RMSE and MAE)
# =============================================================================
def split_ratings(ratings, test_size=0.2, random_state=42):
    """Split ratings into 80% training and 20% testing.

    stratify=userId means every user keeps about 80% of their ratings in
    train and 20% in test, so we can test every user.
    random_state=42 makes the split the same every time we run it.
    """
    return train_test_split(ratings, test_size=test_size,
                            random_state=random_state,
                            stratify=ratings["userId"])


def evaluate_models(ratings, test_size=0.2, random_state=42):
    """Train on the training set only, then predict the hidden test ratings.

    No data leakage: the matrix, user averages and similarities are all built
    from TRAIN ratings. The test ratings are only used at the very end to
    measure the error.

    Returns (results_table, predictions_table).
    """
    train, test = split_ratings(ratings, test_size, random_state)
    model = train_model(train)

    # We can only score movies the model knows (rated 10+ times in train).
    test = test[test["movieId"].isin(model["matrix"].columns)].copy()

    # Predict for each user once (all movies at the same time), then pick out
    # the movies that are in that user's test set.
    rows = []
    for user_id, user_test in test.groupby("userId"):
        user_based = predict_user_based(user_id, model)["predicted_rating"]
        item_based = predict_item_based(user_id, model)["predicted_rating"]
        for movie_id, actual in zip(user_test["movieId"], user_test["rating"]):
            rows.append({
                "userId": user_id,
                "movieId": movie_id,
                "actual": actual,
                "User-Based": user_based[movie_id],
                "Item-Based": item_based[movie_id],
                # Baseline: just guess the user's average rating.
                "Baseline (user average)": model["user_means"][user_id],
            })
    predictions = pd.DataFrame(rows)

    results = []
    for method in ["User-Based", "Item-Based", "Baseline (user average)"]:
        mse = mean_squared_error(predictions["actual"], predictions[method])
        mae = mean_absolute_error(predictions["actual"], predictions[method])
        results.append({"Method": method,
                        "RMSE": round(float(np.sqrt(mse)), 4),
                        "MAE": round(float(mae), 4)})

    info = {"train_ratings": len(train), "test_ratings_scored": len(predictions)}
    return pd.DataFrame(results), predictions, info


# =============================================================================
# Run `python recommender.py` for a quick demo + evaluation.
# =============================================================================
if __name__ == "__main__":
    from analysis import load_data

    ratings, movies = load_data()
    model = train_model(ratings)
    print("Rating matrix size (users x movies):", model["matrix"].shape)

    user = 1
    for method in METHODS:
        print(f"\nTop 5 {method} recommendations for user {user}:")
        recs = recommend_movies(user, model, movies, method)
        print(recs[["title", "predicted_rating", "reason"]].to_string(index=False))

    print("\nEvaluating (80/20 train-test split)...")
    results, _, info = evaluate_models(ratings)
    print(info)
    print(results.to_string(index=False))
