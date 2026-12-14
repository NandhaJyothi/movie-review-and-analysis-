# 📘 CineMatch Learning Guide – the code explained, section by section

Read this with the code open side by side. The order matches how data flows through the project.

---

## Part A – Python and pandas basics you need

| Concept | Example | Meaning |
|---|---|---|
| Import | `import pandas as pd` | Load a library and give it a short nickname |
| Function | `def load_data(data_dir):` | A reusable block of code with inputs (parameters) and an output (`return`) |
| DataFrame | `ratings` | A table (rows × columns), like an Excel sheet |
| Column | `ratings["rating"]` | One column of the table (a **Series**) |
| Filter | `stats[stats["num_ratings"] >= 50]` | Keep rows where the condition is True |
| Group | `ratings.groupby("userId")` | Split rows into groups (one per user) and summarise each |
| Merge | `ratings.merge(movies, on="movieId")` | Join two tables using a shared column (like VLOOKUP) |
| Pivot | `ratings.pivot(index="userId", columns="movieId", values="rating")` | Turn a long list into a grid |
| NaN | `np.nan` | "Missing value": here it means "not rated" |
| Dictionary | `{"users": 610}` | Named values: `summary["users"]` → 610 |
| `if __name__ == "__main__":` | bottom of each `.py` | Runs only when you run the file directly (`python analysis.py`), not when you import it |

---

## Part B – `analysis.py` (data analysis)

### B1. `load_data()`
```python
ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
```
* `pd.read_csv` reads a CSV file into a DataFrame.
* `os.path.join` builds a file path that works on Mac and Windows.

```python
movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
```
* `.str` gives text functions for a whole column.
* `r"\((\d{4})\)\s*$"` is a **regular expression** (a text pattern): "a bracket, 4 digits, a bracket, at the end".
  `"Toy Story (1995)"` → `1995`.
* `clean_title` removes the year and turns `"Matrix, The"` into `"The Matrix"` for the movie cards.

### B2. `dataset_summary()`
* `nunique()` counts distinct values (610 different users).
* **Sparsity** = `1 − ratings / (users × movies)` = **98.3%**. Almost the whole user × movie grid is empty.

### B3. `genre_counts()`: the split/explode trick
```
movieId  genres                 → split("|") →  ["Action","Comedy"]  → explode() →  movieId  genre
1        Action|Comedy                                                              1        Action
                                                                                    1        Comedy
```
Then we merge with ratings and `groupby("genre").agg(num_ratings=("rating","size"), avg_rating=("rating","mean"))`.
`agg` computes several summaries at once: `size` = count of rows, `mean` = average.

### B4. `rating_distribution()`
`value_counts()` counts how many times each value appears; `sort_index()` orders them 0.5 → 5.0.

### B5. `movie_stats()`, `most_rated_movies()`, `top_rated_movies()`
* One row per movie: `avg_rating` and `num_ratings`.
* `sort_values(..., ascending=False).head(10)` → the top 10.
* `top_rated_movies` uses `min_ratings=50`, because a movie with one 5★ rating isn't really "the best movie".

### B6. User functions
* `most_active_users()`: groupby `userId`, count and average.
* `user_history()`: the movies a user has rated, best first (shown in the app).
* `user_favourite_genres()`: the user's most-rated genres (the "taste profile").

---

## Part C – `recommender.py` (the machine learning part)

### C1. The rating matrix: `build_rating_matrix()`
```
           movie 1   movie 2   movie 3
user 1       4.0       NaN       5.0
user 2       NaN       3.0       NaN
user 3       5.0       4.0       NaN
```
* Size after filtering: **610 users × 2,269 movies**.
* We first keep only movies with **10+ ratings** (`filter_popular_movies`). With only 1–2 ratings, a movie's similarity
  scores would be pure chance.

### C2. Mean-centering: `center_ratings()`
```python
user_means = matrix.mean(axis=1)            # axis=1 → average across each ROW (user)
centered = matrix.sub(user_means, axis=0)   # subtract each user's average from their row
```
Example: Riya rates everything 4–5 (average 4.5); Sam rates 1–3 (average 2). A 4★ from Riya is *below* her average (−0.5),
but a 3★ from Sam is *above* his (+1). Centering makes "liked it" mean the same thing for everyone.

### C3. Cosine similarity: `compute_user_similarity()` / `compute_item_similarity()`
```python
sim = cosine_similarity(centered.fillna(0))
```
* `fillna(0)`: unrated becomes 0, which after centering means "neutral". It doesn't change the similarity.
* scikit-learn computes the similarity of **every pair of rows** at once → a 610 × 610 table.
* For movies we use `.T` (transpose: flip rows and columns), so each row is a movie → 2,269 × 2,269.

**Worked example (by hand):**
```
Asha = [5, 1, 4]    Ben = [4, 2, 5]
dot product = 5×4 + 1×2 + 4×5 = 42
|Asha| = √(25+1+16) = 6.48     |Ben| = √(16+4+25) = 6.71
cosine = 42 / (6.48 × 6.71) = 0.97   → very similar taste
```

### C4. `train_model()`
It runs C1 → C3 and stores everything in a **dictionary** called `model`:
`matrix`, `centered`, `user_means`, `user_sim`, `item_sim`.
"Training" for collaborative filtering simply means **building these tables**. There is no gradient descent or
neural network.

### C5. User-based prediction: `predict_user_based()`

**Formula:** `prediction = your average + Σ(sim × neighbour's centered rating) / Σ(sim)`

**Tiny example.** You (average 3.5) haven't seen *Inception*. Your 2 most similar users have:

| Neighbour | Similarity | Their rating | Their average | Centered |
|---|---|---|---|---|
| Priya | 0.8 | 5 | 4.0 | +1.0 |
| Arjun | 0.4 | 3 | 3.5 | −0.5 |

adjustment = (0.8×1.0 + 0.4×(−0.5)) / (0.8 + 0.4) = 0.6 / 1.2 = **+0.5** → prediction = 3.5 + 0.5 = **4.0 ★**

**How the code does it for all movies at once (numpy):**
1. `sims`: your similarity to all 610 users. Set yourself to 0 and negatives to 0.
2. `weights = np.where(has_rated, sims[:, None], 0)`: a 610 × 2,269 grid holding the neighbour's similarity where they
   rated the movie, and 0 elsewhere. (`np.where(condition, a, b)` = "a if condition else b", for every cell.)
3. `keep_top_k(weights, 30, axis=0)`: for each movie keep only the **30 most similar** raters.
4. `numerator / denominator` gives the weighted average. `np.divide(..., where=denominator > 0)` avoids dividing by zero.
5. `np.clip(..., 0.5, 5.0)` keeps the prediction inside the valid star range.
6. `support` = how many neighbours were used. Recommendations need at least 3 (`MIN_SUPPORT`).

### C6. Item-based prediction: `predict_item_based()`
**Formula:** `prediction = your average + Σ(sim(movie, j) × your centered rating of j) / Σ(sim)`
where *j* are the 30 movies **you rated** that are most similar to the target movie.

**Tiny example.** You (average 3.5) haven't seen *Toy Story 2*. Similar movies you rated:

| Your movie | Similarity to Toy Story 2 | Your rating | Centered |
|---|---|---|---|
| Toy Story | 0.6 | 5 | +1.5 |
| Shrek | 0.3 | 4 | +0.5 |

adjustment = (0.6×1.5 + 0.3×0.5) / 0.9 = 1.05 / 0.9 = **+1.17** → prediction = **4.67 ★**

In code, `sims @ user_centered` is a **matrix multiplication** (`@`), which does "multiply and add" for all 2,269 movies in one step.

### C7. `recommend_movies()`
1. Predict ratings for all movies with the chosen method.
2. **Remove movies the user already rated** (`drop(already_rated)`), so we only recommend new ones.
3. Remove predictions with less than 3 neighbours of support.
4. Sort by predicted rating → `head(5)`.
5. Merge with `movies` to add the title and genres, then add `method` and a human-readable `reason`.

### C8. Evaluation: `evaluate_models()`
```python
train, test = train_test_split(ratings, test_size=0.2, random_state=42, stratify=ratings["userId"])
model = train_model(train)                 # ← ONLY training data
```
* `test_size=0.2` → 20% of the ratings are hidden.
* `stratify=userId` → each user is split about 80/20, so every user can be tested.
* `random_state=42` → the same split every time (reproducible results).
* **No data leakage:** averages, matrix and similarities never see the test ratings.
* Test movies the model doesn't know (fewer than 10 training ratings) can't be scored and are skipped: 15,281 of ~20k are scored.

```
MAE  = mean(|actual − predicted|)
RMSE = sqrt(mean((actual − predicted)²))
```
**Example:** actual = [4, 3, 5], predicted = [3.5, 3, 3]
errors = [0.5, 0, 2] → MAE = 2.5/3 = **0.83**; RMSE = √((0.25+0+4)/3) = √1.42 = **1.19**.
RMSE is larger because the one big mistake (2 stars) gets squared.

---

## Part D – `app.py` (Streamlit)

| Code | What it does |
|---|---|
| `st.set_page_config(layout="wide")` | Page title, icon and full-width layout |
| `st.markdown("<style>…</style>", unsafe_allow_html=True)` | Our own CSS styling for cards and the hero banner |
| `@st.cache_data` / `@st.cache_resource` | Remember slow results, so the model is trained only once |
| `st.sidebar.radio(...)` | The navigation menu; `if page == ...` decides which page to draw |
| `st.columns(5)` | Side-by-side columns, used for the card grid |
| `st.metric(label, value)` | The big number tiles |
| `st.number_input`, `st.slider`, `st.selectbox`, `st.text_input`, `st.segmented_control` | Input widgets |
| `st.plotly_chart(fig)` | Shows an interactive Plotly chart (hover, zoom) |
| `st.dataframe(df)` | An interactive table (sort, scroll) |
| `st.tabs([...])` | Tabs on the Insights page |
| `st.session_state` | Memory between reruns (used by "Surprise me!") |
| `movie_card()` | Builds HTML for one card: genre emoji and colour, title, chips, score, reason. `html.escape` makes titles with `&` or `<` safe |

**Key idea:** Streamlit **re-runs the whole script from top to bottom** every time you interact with it.
That's why the caching decorators matter: without them, the model would be retrained on every click.

---

## Part E – Experiments to try (great for showing understanding)

1. In `recommender.py`, change `NUM_NEIGHBOURS = 30` to `10` or `60`, then run `python recommender.py` and compare RMSE.
2. Change `MIN_MOVIE_RATINGS` to `5` or `20`. What happens to the matrix size and the errors?
3. In the notebook, change `USER = 42` to your favourite number.
4. In the app's "How It Works" page, set Ben's ratings opposite to Asha's and watch the centered cosine go negative.
