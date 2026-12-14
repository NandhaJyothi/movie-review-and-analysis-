# 🎤 CineMatch – Presentation Guide

A suggested 10–12 slide presentation, with what to say on each slide.
Charts for the slides are in the `images/` folder (created by the notebook).

---

### Slide 1 – Title
**CineMatch – Smart Movie Ratings Analysis and Recommender System**
Name, roll number, guide, college.

### Slide 2 – Problem statement
* Streaming platforms have thousands of movies, and users can't browse them all.
* **Goal:** analyse movie ratings and recommend **5 unseen movies** each user is likely to enjoy.
* Approach: **collaborative filtering**, which learns only from ratings, not from plot or actors.

### Slide 3 – Dataset
* **MovieLens Small** (GroupLens Research, University of Minnesota)
* 100,836 ratings · 610 users · 9,742 movies · ratings from 0.5 to 5.0 stars
* `ratings.csv` (userId, movieId, rating, timestamp) and `movies.csv` (movieId, title, genres)
* **98.3% sparse**: most users have rated only a tiny fraction of the movies

### Slide 4 – Technologies
Python · Pandas (tables) · NumPy (maths) · Matplotlib/Seaborn (static charts) ·
Scikit-learn (cosine similarity, train/test split, metrics) · Plotly (interactive charts) ·
Streamlit (web app) · Jupyter (notebook)

### Slide 5 – System architecture
```
 Data (CSV) → analysis.py → recommender.py → app.py (Streamlit UI)
                   │               │
              Insights/charts   matrix → centering → cosine similarity
                                 → predictions → top 5 → RMSE/MAE
```
Explain the three layers: **data analysis**, **recommendation engine** and **user interface**.
The notebook uses the same functions.

### Slide 6 – Data analysis findings (use images 1–6)
* Drama, Comedy and Action are the most-rated genres
* 4.0★ is the most common rating; the average is 3.5 (people rate movies they chose to watch)
* Forrest Gump, Shawshank Redemption and Pulp Fiction are the most-rated movies
* Top users rated 1,000–2,700 movies; the median user rated 70
* **Long tail:** 77% of movies have fewer than 10 ratings, so we filter them out for the model

### Slide 7 – Cosine similarity
Show the Asha/Ben/Chris table and work through the calculation (0.97 vs 0.42).
Then explain **mean-centering**: subtract each user's average, so strict and generous raters become comparable
and opposite tastes get negative similarity.

### Slide 8 – User-based vs item-based CF
| | User-Based | Item-Based |
|---|---|---|
| Idea | Similar **people** | Similar **movies** |
| Similarity table | 610 × 610 users | 2,269 × 2,269 movies |
| Prediction | Your avg + neighbours' opinion | Your avg + your opinion of similar movies |
| Explanation shown | "N similar users rated it 4+" | "Because you liked X" |

### Slide 9 – Evaluation
* 80/20 train-test split, stratified by user, `random_state=42`
* Model built **only from training data** → no data leakage
* 15,281 hidden ratings predicted

| Method | RMSE | MAE |
|---|---|---|
| User-Based | 0.844 | 0.640 |
| **Item-Based** | **0.830** | **0.629** |
| Baseline (user average) | 0.924 | 0.716 |

Both beat the baseline by about 10%. Item-based wins because movie similarities rest on many ratings.

### Slide 10 – Live demo (Streamlit)
1. **Home**: hero banner, stats, most popular and top-rated cards
2. **Discover**: filter by genre and year, then "Movies like this one" and 🎲 "Surprise me"
3. **My Recommendations**: enter a user ID (try 1, 42, 414), taste profile, top 5 from both methods with reasons, taste twins and rating history
4. **Insights**: the 6 interactive charts
5. **Model Comparison**: RMSE/MAE table and charts
6. **How It Works**: move the sliders and watch cosine similarity change live

### Slide 11 – What makes CineMatch unique
* **Explainable** recommendations ("Because you liked Pulp Fiction")
* **Taste profile** and "taste twins" for each user
* Side-by-side **method comparison**, showing how many movies both methods agree on
* **Interactive cosine similarity** teaching demo
* Genre-themed movie cards (no poster dependency)

### Slide 12 – Limitations and future work
* **Cold start**: new users and new movies have no ratings → could add content-based filtering (genres)
* Data ends in 2018
* Future: a hybrid model (CF + genres), matrix factorisation (SVD), posters via the TMDB API, user login to rate movies live

### Slide 13 – Conclusion
CineMatch analyses 100k ratings, builds two collaborative filtering recommenders with cosine similarity,
recommends 5 personalised movies with explanations, and shows that item-based CF is the most accurate (RMSE 0.83).

---

## Demo checklist (before the presentation)
- [ ] `source .venv/bin/activate`
- [ ] `streamlit run app.py`, then open the "Model Comparison" page once, so the ~15 s evaluation is cached
- [ ] Have the notebook open with outputs visible as a backup
- [ ] Good demo users: **1** (generous rater), **42** (440 ratings, varied taste), **414** (most active user)
