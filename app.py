"""
app.py - CineMatch Streamlit web application.

Run it with:   streamlit run app.py
Then open the link it prints (usually http://localhost:8501).

How Streamlit works: it runs this script from top to bottom, and runs it AGAIN
every time you click a button or change an input. The @st.cache_... decorators
remember slow results (loading data, training the model) so they are only
computed once.

Pages (chosen in the sidebar):
    Home  |  Discover  |  My Recommendations  |  Insights  |  Model Comparison  |  How It Works
"""

import html

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# -----------------------------------------------------------------------------
# If someone runs "python app.py" (or presses VS Code's ▶ Run button), the
# Streamlit server is not running, so nothing would appear in the browser.
# runtime.exists() checks for the server; if it's missing, we start it
# ourselves, exactly as if you had typed:  streamlit run app.py
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from streamlit import runtime
    if not runtime.exists():
        from streamlit.web import cli
        sys.argv = ["streamlit", "run", __file__] + sys.argv[1:]
        sys.exit(cli.main())

import analysis as an
import recommender as rec

# -----------------------------------------------------------------------------
# PAGE SETUP + STYLE
# -----------------------------------------------------------------------------
st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

GOLD = "#F4B942"
BLUE = "#5B8DEF"
GREY = "#9AA0A6"
METHOD_COLOURS = {"User-Based": BLUE, "Item-Based": GOLD,
                  "Baseline (user average)": GREY}

# Each genre gets an emoji and a gradient colour for its movie card.
GENRE_STYLE = {
    "Action": ("💥", "#c0392b", "#6e1a12"), "Adventure": ("🧭", "#d35400", "#6b2b00"),
    "Animation": ("🎨", "#16a085", "#0b5345"), "Children": ("🧸", "#27ae60", "#145a32"),
    "Comedy": ("😂", "#f39c12", "#7e5109"), "Crime": ("🕵️", "#34495e", "#17202a"),
    "Documentary": ("🎥", "#7f8c8d", "#3c4142"), "Drama": ("🎭", "#8e44ad", "#4a235a"),
    "Fantasy": ("🧙", "#9b59b6", "#4a2360"), "Film-Noir": ("🚬", "#2c3e50", "#0b1015"),
    "Horror": ("👻", "#6c1a1a", "#1a0505"), "IMAX": ("🎞️", "#2980b9", "#123e5c"),
    "Musical": ("🎵", "#e84393", "#7a1f4b"), "Mystery": ("🔍", "#4b3f72", "#221c36"),
    "Romance": ("❤️", "#e74c3c", "#7b241c"), "Sci-Fi": ("🚀", "#2e86c1", "#103a57"),
    "Thriller": ("🔪", "#555b6e", "#22252e"), "War": ("🪖", "#6e7f3a", "#323a19"),
    "Western": ("🤠", "#a0522d", "#4d2614"),
}
DEFAULT_STYLE = ("🎬", "#3a3f58", "#1b1e2b")

# CSS = the styling language of web pages. unsafe_allow_html lets us use it.
st.markdown("""
<style>
.hero {padding: 2.2rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;
       background: linear-gradient(120deg, #1b1e2b 0%, #3a2a5c 55%, #7a4b12 100%);}
.hero h1 {font-size: 3rem; margin: 0; color: white;}
.hero p  {font-size: 1.15rem; color: #e6e6e6; margin: .4rem 0 0 0;}
.card {border-radius: 14px; padding: 14px; min-height: 230px; color: white;
       display: flex; flex-direction: column; justify-content: space-between;
       box-shadow: 0 4px 14px rgba(0,0,0,.35); margin-bottom: 12px;}
.card .emoji {font-size: 2.3rem;}
.card .title {font-weight: 700; font-size: 1.02rem; line-height: 1.25; margin-top: 4px;}
.card .year  {opacity: .8; font-size: .85rem;}
.chip {display: inline-block; background: rgba(255,255,255,.18); border-radius: 10px;
       padding: 1px 8px; margin: 2px 2px 0 0; font-size: .72rem;}
.score {font-size: 1.05rem; font-weight: 700; color: #ffd76a; margin-top: 6px;}
.why {font-size: .75rem; opacity: .85; margin-top: 4px; font-style: italic;}
.step {background: #1b1e2b; border-radius: 14px; padding: 16px; height: 100%;
       border-top: 4px solid #F4B942;}
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# LOAD DATA + TRAIN MODEL (cached = done only once)
# -----------------------------------------------------------------------------
@st.cache_data
def get_data():
    ratings, movies = an.load_data()
    stats = an.movie_stats(ratings, movies)
    return ratings, movies, stats


@st.cache_resource
def get_model(_ratings):
    # The leading "_" tells Streamlit not to try to hash this big table.
    return rec.train_model(_ratings)


@st.cache_data
def get_evaluation(_ratings):
    return rec.evaluate_models(_ratings)


ratings, movies, stats = get_data()
with st.spinner("Training CineMatch... (first run only)"):
    model = get_model(ratings)


# -----------------------------------------------------------------------------
# HELPER: draw movie cards
# -----------------------------------------------------------------------------
def movie_card(title, year, genres, score_text, why=""):
    """Return the HTML for one movie card."""
    genre_list = [g for g in str(genres).split("|") if g != "(no genres listed)"]
    emoji, c1, c2 = GENRE_STYLE.get(genre_list[0] if genre_list else "", DEFAULT_STYLE)
    chips = "".join(f'<span class="chip">{html.escape(g)}</span>' for g in genre_list[:3])
    year_text = "" if pd.isna(year) else str(year)
    why_html = f'<div class="why">{html.escape(why)}</div>' if why else ""
    return f"""
    <div class="card" style="background: linear-gradient(160deg, {c1}, {c2});">
      <div><div class="emoji">{emoji}</div>
           <div class="title">{html.escape(str(title))}</div>
           <div class="year">{year_text}</div></div>
      <div>{chips}<div class="score">{score_text}</div>{why_html}</div>
    </div>"""


def show_cards(df, score_col, score_fmt, why_col=None, per_row=5):
    """Show a DataFrame of movies as a grid of cards."""
    rows = df.to_dict("records")
    for start in range(0, len(rows), per_row):
        cols = st.columns(per_row)
        for col, movie in zip(cols, rows[start:start + per_row]):
            why = movie[why_col] if why_col else ""
            col.markdown(movie_card(movie["clean_title"], movie["year"], movie["genres"],
                                    score_fmt.format(movie[score_col]), why),
                         unsafe_allow_html=True)


def stars(value):
    """4.5 -> '★★★★½'"""
    return "★" * int(value) + ("½" if value % 1 >= 0.5 else "")


# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🎬 CineMatch")
st.sidebar.caption("Smart Movie Ratings Analysis & Recommender")
page = st.sidebar.radio("Navigate", ["🏠 Home", "🔍 Discover", "🎯 My Recommendations",
                                     "📊 Insights", "⚖️ Model Comparison", "💡 How It Works"])
st.sidebar.divider()
st.sidebar.caption("Data: MovieLens Small (GroupLens, University of Minnesota)")


# =============================================================================
# PAGE 1 - HOME
# =============================================================================
if page == "🏠 Home":
    st.markdown("""<div class="hero"><h1>🎬 CineMatch</h1>
        <p>Find your next favourite film, powered by the ratings of 610 movie lovers.</p></div>""",
                unsafe_allow_html=True)

    summary = an.dataset_summary(ratings, movies)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎞️ Movies", f"{summary['movies_in_catalogue']:,}")
    c2.metric("👥 Users", f"{summary['users']:,}")
    c3.metric("⭐ Ratings", f"{summary['ratings']:,}")
    c4.metric("📈 Average rating", f"{summary['average_rating']} / 5")

    st.subheader("🔥 Most popular right now")
    show_cards(an.most_rated_movies(stats, 5), "num_ratings", "👥 {:,} ratings")

    st.subheader("🏆 All-time top rated")
    top = an.top_rated_movies(stats, min_ratings=50, n=5)
    show_cards(top, "avg_rating", "⭐ {:.2f} / 5")

    st.subheader("How CineMatch works")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="step"><h4>1️⃣ You rate</h4>Every user has rated at least '
                '20 movies. That rating history is your taste fingerprint.</div>',
                unsafe_allow_html=True)
    s2.markdown('<div class="step"><h4>2️⃣ We compare</h4>Cosine similarity finds users '
                'and movies with matching rating patterns.</div>', unsafe_allow_html=True)
    s3.markdown('<div class="step"><h4>3️⃣ You discover</h4>We predict your rating for '
                'unseen movies and show you the top 5.</div>', unsafe_allow_html=True)


# =============================================================================
# PAGE 2 - DISCOVER
# =============================================================================
elif page == "🔍 Discover":
    st.title("🔍 Discover Movies")

    all_genres = sorted(an.genre_counts(ratings, movies)["genre"])
    f1, f2, f3 = st.columns([2, 2, 3])
    search = f1.text_input("Search title", placeholder="e.g. matrix")
    genre = f2.selectbox("Genre", ["All genres"] + all_genres)
    years = f3.slider("Release years", 1900, 2018, (1980, 2018))
    f4, f5 = st.columns(2)
    min_count = f4.slider("Minimum number of ratings", 1, 100, 20)
    sort_by = f5.radio("Sort by", ["Average rating", "Popularity"], horizontal=True)

    found = stats[(stats["num_ratings"] >= min_count)
                  & stats["year"].between(years[0], years[1])]
    if search:
        found = found[found["title"].str.contains(search, case=False, regex=False)]
    if genre != "All genres":
        found = found[found["genres"].str.contains(genre, regex=False)]
    sort_col = "avg_rating" if sort_by == "Average rating" else "num_ratings"
    found = found.sort_values(sort_col, ascending=False)

    st.caption(f"{len(found):,} movies match your filters")
    if found.empty:
        st.warning("No movies found, so try relaxing the filters.")
    else:
        show_cards(found.head(10), "avg_rating", "⭐ {:.2f} / 5")
        with st.expander("See all matching movies as a table"):
            st.dataframe(found[["title", "genres", "avg_rating", "num_ratings"]],
                         hide_index=True)

    st.divider()
    left, right = st.columns([3, 1])
    left.subheader("🎞️ Movies like this one")
    if right.button("🎲 Surprise me!", type="primary"):
        gems = stats[(stats["avg_rating"] >= 4) & (stats["num_ratings"] >= 30)]
        st.session_state["surprise"] = int(gems.sample(1)["movieId"].iloc[0])

    # Only movies inside the model (10+ ratings) have similarity scores.
    options = stats[stats["movieId"].isin(model["item_sim"].index)]
    options = options.sort_values("num_ratings", ascending=False)
    ids = options["movieId"].tolist()
    default_id = st.session_state.get("surprise", ids[0])
    chosen = st.selectbox("Pick a movie you like", ids, index=ids.index(default_id),
                          format_func=lambda m: options.set_index("movieId").loc[m, "title"])
    st.caption("Item-based similarity: these movies were rated in a similar way by the same users.")
    show_cards(rec.similar_movies(chosen, model, movies, n=5),
               "similarity", "🔗 {:.0%} similar")


# =============================================================================
# PAGE 3 - MY RECOMMENDATIONS
# =============================================================================
elif page == "🎯 My Recommendations":
    st.title("🎯 Your Personal Recommendations")

    c1, c2 = st.columns([1, 2])
    user_id = c1.number_input("Enter your User ID (1 – 610)", min_value=1,
                              max_value=int(ratings["userId"].max()), value=1, step=1)
    method = c2.segmented_control("Recommendation method",
                                  ["User-Based", "Item-Based", "Compare both"],
                                  default="Compare both")
    method = method or "Compare both"

    history = an.user_history(user_id, ratings, movies)
    fav = an.user_favourite_genres(user_id, ratings, movies)

    # --- Taste profile ---
    st.subheader(f"🧬 Taste profile of user {user_id}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Movies rated", len(history))
    m2.metric("Average rating given", f"{history['rating'].mean():.2f} ★")
    m3.metric("Favourite genre", fav["genre"].iloc[0])
    fig = px.bar(fav, x="movies_rated", y="genre", orientation="h", color="avg_rating",
                 color_continuous_scale="YlOrBr", height=260,
                 labels={"movies_rated": "Movies rated", "genre": "", "avg_rating": "Avg ★"})
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, margin=dict(t=10, b=10))
    st.plotly_chart(fig)

    # --- Recommendations ---
    methods = ["User-Based", "Item-Based"] if method == "Compare both" else [method]
    all_recs = []
    for m in methods:
        recs = rec.recommend_movies(user_id, model, movies, method=m, n=5)
        all_recs.append(recs)
        icon = "👥" if m == "User-Based" else "🎞️"
        st.subheader(f"{icon} Top 5 – {m} Collaborative Filtering")
        show_cards(recs, "predicted_rating", "Predicted ⭐ {:.2f}", why_col="reason")

    table = pd.concat(all_recs)
    st.markdown("**Recommendation table**")
    st.dataframe(table[["clean_title", "genres", "predicted_rating", "method", "reason"]]
                 .rename(columns={"clean_title": "Movie title", "genres": "Genre",
                                  "predicted_rating": "Predicted rating",
                                  "method": "Method", "reason": "Why"}),
                 hide_index=True)

    if method == "Compare both":
        overlap = set(all_recs[0]["movieId"]) & set(all_recs[1]["movieId"])
        st.info(f"Both methods agree on {len(overlap)} of 5 movies. Different methods "
                "look at your taste from different angles.")

    # --- Similar users + history ---
    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.markdown("**👥 Your taste twins** (most similar users)")
        twins = rec.similar_users(user_id, model).reset_index()
        twins.columns = ["User ID", "Similarity"]
        st.dataframe(twins, hide_index=True,
                     column_config={"Similarity": st.column_config.ProgressColumn(
                         min_value=0, max_value=1, format="%.2f")})
    with col_b:
        st.markdown(f"**📜 Movies you have rated ({len(history)})**")
        shown = history.assign(stars=history["rating"].apply(stars))
        st.dataframe(shown[["title", "genres", "rating", "stars"]], hide_index=True,
                     height=300)


# =============================================================================
# PAGE 4 - INSIGHTS (data analysis)
# =============================================================================
elif page == "📊 Insights":
    st.title("📊 Movie Ratings Insights")
    tabs = st.tabs(["🎭 Genres", "⭐ Rating distribution", "🔥 Most-rated movies",
                    "👥 Active users", "📈 Average ratings", "🔢 Ratings per movie"])

    with tabs[0]:
        genres = an.genre_counts(ratings, movies)
        fig = px.bar(genres, x="num_ratings", y="genre", orientation="h",
                     color="avg_rating", color_continuous_scale="Viridis",
                     hover_data=["num_movies"], height=550,
                     labels={"num_ratings": "Number of ratings", "genre": "",
                             "avg_rating": "Avg rating", "num_movies": "Movies"})
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig)
        st.info("**Drama, Comedy and Action** get the most ratings, so they are the most "
                "watched genres. Colour shows the average rating: Film-Noir and War are "
                "rated highest, but have far fewer ratings.")

    with tabs[1]:
        dist = an.rating_distribution(ratings)
        fig = px.bar(dist, x="rating", y="count", color_discrete_sequence=[GOLD],
                     labels={"rating": "Stars", "count": "Number of ratings"})
        fig.update_xaxes(dtick=0.5)
        st.plotly_chart(fig)
        st.info("**4.0 is the most common rating**, and whole stars are more popular than "
                "half stars. People mostly rate films they chose to watch and enjoyed, so the "
                "average is about 3.5.")

    with tabs[2]:
        n = st.slider("How many movies?", 5, 25, 10)
        top = an.most_rated_movies(stats, n)
        fig = px.bar(top, x="num_ratings", y="title", orientation="h", color="avg_rating",
                     color_continuous_scale="YlOrBr", height=max(350, n * 28),
                     labels={"num_ratings": "Number of ratings", "title": "",
                             "avg_rating": "Avg rating"})
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig)
        st.info("The most-rated movies are 1990s classics such as *Forrest Gump*, "
                "*Shawshank Redemption* and *Pulp Fiction*. Lots of ratings make their "
                "similarities very reliable.")

    with tabs[3]:
        active = an.most_active_users(ratings, 10)
        active["user"] = "User " + active["userId"].astype(str)
        fig = px.bar(active, x="user", y="num_ratings", color="avg_rating_given",
                     color_continuous_scale="Bluered_r",
                     labels={"user": "", "num_ratings": "Number of ratings",
                             "avg_rating_given": "Avg rating given"})
        st.plotly_chart(fig)
        per_user = an.ratings_per_user(ratings)
        st.info(f"A few super-users rated over 1,000 movies, while the median user rated "
                f"{per_user['num_ratings'].median():.0f}. Some are generous and others are "
                "strict (user 599 averages 2.6★), which is why we subtract each user's "
                "average before comparing them.")

    with tabs[4]:
        min_r = st.slider("Only movies with at least this many ratings", 1, 100, 1)
        subset = stats[stats["num_ratings"] >= min_r]
        fig = px.histogram(subset, x="avg_rating", nbins=40, color_discrete_sequence=["#8e44ad"],
                           labels={"avg_rating": "Average rating"})
        st.plotly_chart(fig)
        st.info("Most movies average **3–4 stars**. With a minimum of 1 rating you see spikes at "
                "whole numbers: movies rated by only one person. Move the slider up to see "
                "the distribution become smooth and reliable.")

    with tabs[5]:
        fig = px.scatter(stats, x="num_ratings", y="avg_rating", hover_name="title",
                         opacity=0.4, color_discrete_sequence=[BLUE],
                         labels={"num_ratings": "Number of ratings",
                                 "avg_rating": "Average rating"})
        st.plotly_chart(fig)
        few = (stats["num_ratings"] < 10).mean()
        st.info(f"This is a **long tail**: {few:.0%} of movies have fewer than 10 ratings, "
                "while a few blockbusters have 300+. Hover over the dots to see titles. "
                "The recommender only uses movies with 10+ ratings.")


# =============================================================================
# PAGE 5 - MODEL COMPARISON
# =============================================================================
elif page == "⚖️ Model Comparison":
    st.title("⚖️ User-Based vs Item-Based")
    with st.spinner("Evaluating both models on the hidden test set (about 15 seconds)..."):
        results, predictions, info = get_evaluation(ratings)

    best = results.sort_values("RMSE").iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Training ratings (80%)", f"{info['train_ratings']:,}")
    c2.metric("Test ratings scored (20%)", f"{info['test_ratings_scored']:,}")
    c3.metric("🏆 Most accurate", best["Method"], f"RMSE {best['RMSE']:.3f}",
              delta_color="off")

    st.dataframe(results, hide_index=True)

    melted = results.melt(id_vars="Method", var_name="Metric", value_name="Error")
    fig = px.bar(melted, x="Metric", y="Error", color="Method", barmode="group",
                 text_auto=".3f", color_discrete_map=METHOD_COLOURS,
                 title="Prediction error (lower is better)")
    st.plotly_chart(fig)

    # How far off were the predictions? (error = predicted - actual)
    errors = pd.DataFrame({m: predictions[m] - predictions["actual"]
                           for m in ["User-Based", "Item-Based"]})
    errors = errors.melt(var_name="Method", value_name="Error (stars)")
    fig2 = px.histogram(errors, x="Error (stars)", color="Method", barmode="overlay",
                        nbins=60, opacity=0.6, color_discrete_map=METHOD_COLOURS,
                        title="Distribution of prediction errors (0 = perfect)")
    st.plotly_chart(fig2)

    st.markdown("""
#### How the evaluation works
1. **Split**: 80% of ratings for training and 20% hidden for testing (each user is split 80/20).
2. **Train**: the rating matrix, user averages and similarities are built from **training data only**.
   The model never sees the test ratings, so there is **no data leakage**.
3. **Predict**: for every hidden rating, both methods predict a score.
4. **Measure**:
   * **MAE** = average of |actual − predicted|, i.e. how many stars we are off on average.
   * **RMSE** = √(average of (actual − predicted)²), which punishes big mistakes more.
5. **Baseline**: always guessing the user's average rating. A useful model must beat it.

**Result:** both methods beat the baseline. **Item-based is slightly more accurate**, because each
movie has many ratings, so movie-to-movie similarities are more stable than user-to-user ones.
""")


# =============================================================================
# PAGE 6 - HOW IT WORKS (interactive cosine similarity)
# =============================================================================
elif page == "💡 How It Works":
    st.title("💡 How CineMatch Works")

    st.markdown("""
#### Cosine similarity: the heart of CineMatch
Each user is a list of ratings (a **vector**). Cosine similarity measures the **angle** between two
vectors: **1** = identical taste, **0** = unrelated, **−1** = opposite taste.

$$\\cos(A,B)=\\frac{A\\cdot B}{|A|\\times|B|}$$

**Try it!** Move the sliders to change two users' ratings and watch the similarity change.
""")
    films = ["Titanic", "Avengers", "The Notebook", "Toy Story"]
    a_col, b_col = st.columns(2)
    a = [a_col.slider(f"Asha → {f}", 1, 5, v, key=f"a{f}") for f, v in zip(films, [5, 1, 4, 3])]
    b = [b_col.slider(f"Ben → {f}", 1, 5, v, key=f"b{f}") for f, v in zip(films, [4, 2, 5, 3])]
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)

    dot = float(a @ b)
    cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
    ac, bc = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(ac) * np.linalg.norm(bc)
    cos_centered = float(ac @ bc / denom) if denom > 0 else 0.0

    r1, r2 = st.columns(2)
    r1.metric("Plain cosine similarity", f"{cos:.2f}")
    r2.metric("Mean-centered cosine (used by CineMatch)", f"{cos_centered:.2f}")
    st.caption(f"Dot product = {' + '.join(f'{x:.0f}×{y:.0f}' for x, y in zip(a, b))} = {dot:.0f};  "
               f"|Asha| = {np.linalg.norm(a):.2f};  |Ben| = {np.linalg.norm(b):.2f}")
    st.caption("Mean-centering subtracts each user's average first, so 'liked it more than usual' "
               "is positive and 'less than usual' is negative. Opposite tastes then score below 0.")

    st.markdown("""
#### 👥 User-based collaborative filtering
*"People who agreed with you before will agree with you again."*
Find the 30 most similar users who watched a movie, then predict:
**your average + their weighted opinion of it (relative to their own average)**.

#### 🎞️ Item-based collaborative filtering
*"If you liked this, you'll like movies people rate the same way."*
For each unseen movie, find the 30 most similar movies **you** have rated, then predict:
**your average + your weighted opinion of those similar movies**.

#### 🏗️ Pipeline
`ratings.csv + movies.csv` → keep movies with 10+ ratings → **user × movie matrix** (610 × 2,269)
→ subtract user averages → **cosine similarity** (users and movies) → predict unseen ratings
→ **top 5** → evaluated with **RMSE / MAE** on a hidden 20% test set.
""")
