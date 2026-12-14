# 🎬 CineMatch – Smart Movie Ratings Analysis and Recommender System

CineMatch analyses **100,836 movie ratings** from the MovieLens Small dataset and recommends
**5 personalised movies** to any user, using two collaborative filtering methods:

* 👥 **User-Based CF** – "people with taste like yours loved this movie"
* 🎞️ **Item-Based CF** – "this movie is rated like movies you loved"

Both methods use **cosine similarity** and are evaluated with **RMSE** and **MAE** on a hidden test set.
A dark-themed **Streamlit web app** has movie cards, interactive charts and a live cosine-similarity demo.

---

## 1. Project structure

```
movieratingfoldr/
├── data/
│   ├── ratings.csv            # userId, movieId, rating, timestamp  (100,836 rows)
│   ├── movies.csv             # movieId, title, genres              (9,742 rows)
│   └── MovieLens_README.txt   # official dataset licence/description
├── notebooks/
│   └── movie_analysis.ipynb   # full analysis + models, step by step, with charts
├── images/                    # charts saved by the notebook (for slides/report)
├── docs/
│   ├── LEARNING_GUIDE.md      # code explained section by section
│   ├── PRESENTATION_GUIDE.md  # architecture + what to say in the presentation
│   └── VIVA_QUESTIONS.md      # 45 likely viva questions with answers
├── analysis.py                # data analysis functions
├── recommender.py             # user-based CF, item-based CF, evaluation
├── app.py                     # Streamlit web application
├── check_setup.py             # checks all libraries are installed
├── requirements.txt           # library list
├── .streamlit/config.toml     # app theme (dark + gold)
└── README.md
```

## 2. Setup (first time only)

### 2.1 Get the dataset
1. Open <https://grouplens.org/datasets/movielens/latest/>
2. Download **ml-latest-small.zip** ("Small: 100,000 ratings…")
3. Unzip it and copy **`ratings.csv`** and **`movies.csv`** into the `data/` folder

Or from the terminal:
```bash
curl -L -o ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip
cp ml-latest-small/ratings.csv ml-latest-small/movies.csv data/
rm -rf ml-latest-small ml-latest-small.zip
```

### 2.2 Create the virtual environment and install libraries
```bash
cd movieratingfoldr
python3 -m venv .venv              # create a private Python environment
source .venv/bin/activate          # activate it (Windows: .venv\Scripts\activate)
pip install -r requirements.txt    # install the libraries
python check_setup.py              # should end with "All libraries are working!"
```

## 3. How to run

Always activate the environment first: `source .venv/bin/activate`

| What | Command |
|---|---|
| 🌐 Web app | `streamlit run app.py` → opens <http://localhost:8501> |
| 📓 Notebook | Open `notebooks/movie_analysis.ipynb` in VS Code → kernel **Python (CineMatch)** → **Run All** |
| 🧮 Quick text demo + evaluation | `python recommender.py` |
| 📊 Quick analysis report | `python analysis.py` |

Stop the web app with **Ctrl + C** in the terminal.

## 4. Sample input and output

**Input:** User ID = `1`, method = both

**Output (`python recommender.py`):**
```
Top 5 User-Based recommendations for user 1:
                         title  predicted_rating                                         reason
Shawshank Redemption, The (1994)              5.0 201 users with similar taste rated it 4+ stars
             Blade Runner (1982)              5.0  73 users with similar taste rated it 4+ stars
Wallace & Gromit: A Close Shave (1995)        5.0  28 users with similar taste rated it 4+ stars
Dr. Strangelove or: How I Learned ... (1964)  5.0  61 users with similar taste rated it 4+ stars
            Trainspotting (1996)              5.0  56 users with similar taste rated it 4+ stars

Top 5 Item-Based recommendations for user 1:
                   title  predicted_rating                                           reason
American Gangster (2007)              4.90      Because you liked Bedknobs and Broomsticks
         Superbad (2007)              4.87                     Because you liked Fight Club
  Odd Couple, The (1968)              4.85              Because you liked L.A. Confidential
     3:10 to Yuma (2007)              4.84                Because you liked Blazing Saddles
     Time Bandits (1981)              4.84                   Because you liked Ghostbusters
```
(User 1 is a generous rater, with an average of 4.37★, so many predictions reach the 5.0 maximum.)

**Similar movies to *Toy Story (1995)* (item-based):** Toy Story 2 (0.37), Aladdin (0.30),
Toy Story 3 (0.30), Wallace & Gromit: The Wrong Trousers (0.28), The Incredibles (0.25)

**Evaluation (80/20 split, 15,281 test ratings):**

| Method | RMSE | MAE |
|---|---|---|
| User-Based CF | 0.8440 | 0.6405 |
| **Item-Based CF** | **0.8300** | **0.6288** |
| Baseline (user average) | 0.9237 | 0.7161 |

Both methods beat the baseline. Item-based is the most accurate.

## 5. Architecture

```
 ┌──────────────┐   ┌──────────────┐
 │ ratings.csv  │   │  movies.csv  │
 └──────┬───────┘   └──────┬───────┘
        └────────┬─────────┘
                 ▼
        analysis.py ── load_data(), genre_counts(), movie_stats(), ...
                 │                         │
                 ▼                         ▼
        recommender.py              Insights (charts)
   ┌─────────────────────────────┐
   │ filter movies (10+ ratings) │
   │ user × movie matrix         │
   │ subtract user averages      │
   │ cosine similarity           │
   │  ├─ user × user  (610²)     │
   │  └─ movie × movie (2269²)   │
   │ predict → top 5             │
   │ evaluate → RMSE / MAE       │
   └──────────────┬──────────────┘
                  ▼
   ┌───────────────────────────────┐        ┌──────────────────────────┐
   │ app.py (Streamlit web app)    │        │ movie_analysis.ipynb     │
   │ Home · Discover · My Recs ·   │        │ (same functions, step by │
   │ Insights · Comparison · How   │        │  step with explanations) │
   └───────────────────────────────┘        └──────────────────────────┘
```

## 6. Key settings (in `recommender.py`)

| Setting | Value | Meaning |
|---|---|---|
| `MIN_MOVIE_RATINGS` | 10 | Movies with fewer ratings are ignored (too little data) |
| `NUM_NEIGHBOURS` | 30 | Number of similar users/movies used for each prediction (k) |
| `MIN_SUPPORT` | 3 | A recommendation must be backed by at least 3 neighbours |
| Test size | 20% | Share of ratings hidden for evaluation (`random_state=42`) |

## 7. Technologies

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Streamlit · Plotly · Jupyter

## 8. Notes and limitations

* **Posters:** the dataset has no poster images, and fetching them needs a third-party API key,
  so CineMatch uses genre-coloured movie cards instead.
* **Cold start:** a brand-new user with no ratings cannot get collaborative recommendations.
* Data is from 2018 or earlier, so there are no newer movies.

## 9. Dataset credit

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
ACM Transactions on Interactive Intelligent Systems 5, 4. <https://doi.org/10.1145/2827872>
