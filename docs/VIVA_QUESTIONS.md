# 🎓 CineMatch – Viva Questions and Answers

Answers are kept short and simple. Say them in your own words.

---

## A. Project and dataset

**1. What is your project about?**
CineMatch analyses movie ratings from the MovieLens dataset and recommends 5 movies to a user, using user-based and
item-based collaborative filtering with cosine similarity. It's evaluated with RMSE and MAE and shown in a Streamlit web app.

**2. What is a recommender system?**
A system that predicts what a user will like and suggests items, as Netflix, YouTube and Amazon do.

**3. Which dataset did you use and why?**
MovieLens Small from GroupLens (University of Minnesota): 100,836 ratings, 610 users, 9,742 movies. It's a clean,
well-known benchmark, small enough for a laptop, and every user has rated at least 20 movies.

**4. Which files did you use?**
`ratings.csv` (userId, movieId, rating, timestamp) and `movies.csv` (movieId, title, genres). They're joined on `movieId`.

**5. What is the rating scale?**
0.5 to 5.0 stars, in half-star steps.

**6. What is sparsity? How sparse is your data?**
Sparsity is the percentage of the user × movie table that is empty. Ours is 98.3% sparse: users have rated only a tiny
fraction of the movies. This is the main challenge for recommenders.

## B. Data analysis

**7. Which genre is most rated?**
Drama, then Comedy and Action. Film-Noir has the highest *average* rating (3.92), but few ratings.

**8. What does the rating distribution show?**
4.0 is the most common rating and the average is 3.5. Ratings are skewed high because people mostly watch and rate
movies they expect to like.

**9. Why did you require 50+ ratings for the "top-rated" list?**
A movie rated 5★ by one person would otherwise rank as the best ever. A minimum count makes the average reliable.

**10. What is the "long tail"?**
A few movies get hundreds of ratings, while most (77%) get fewer than 10. We filter out movies with fewer than
10 ratings for the model.

**11. Why do some users rate much lower on average?**
People use the scale differently. User 599 averages 2.6★ while others average above 4. We fix this with mean-centering.

## C. Collaborative filtering

**12. What is collaborative filtering?**
Recommending items using the ratings of many users ("collaboration"), without needing details like plot, actors or genre.

**13. What is user-based collaborative filtering?**
Find users whose past ratings are similar to yours, then recommend movies they liked that you haven't seen.
"People like you liked this."

**14. What is item-based collaborative filtering?**
Find movies whose rating patterns are similar to the movies you liked, and recommend those.
"Because you liked Toy Story, try Toy Story 2."

**15. What's the difference between the two?**
User-based compares **people** (a 610 × 610 similarity table); item-based compares **movies** (2,269 × 2,269).
Item-based is usually more stable, because each movie has many ratings.

**16. What is the prediction formula?**
`prediction = user's average + weighted average of (neighbour ratings − their average)`, with the weights being cosine similarities.
User-based uses the neighbours' ratings of the movie; item-based uses the user's own ratings of similar movies.

**17. What is k, and what value did you use?**
The number of neighbours (most similar users or movies) used for each prediction. We used k = 30.

**18. Why not use all users as neighbours?**
Weakly similar users add noise. Using only the top-k most similar gives better predictions and is faster.

**19. How do you make sure recommendations are new to the user?**
We remove every movie the user has already rated before choosing the top 5.

**20. What is "support" in your app?**
The number of neighbours a prediction is based on. We require at least 3, to avoid recommending something based on a single neighbour.

**21. How is the "reason" for each recommendation generated?**
User-based: we count the similar users who rated the movie 4★ or more. Item-based: we show the movie the user
liked (4★+) that is most similar to the recommended one.

## D. Cosine similarity

**22. What is cosine similarity?**
It measures the angle between two vectors: `cos = (A·B) / (|A| × |B|)`.
1 means the same direction (same taste), 0 means unrelated, and −1 means opposite.

**23. Calculate it for A = [5, 1, 4] and B = [4, 2, 5].**
Dot product = 20 + 2 + 20 = 42; |A| = √42 = 6.48; |B| = √45 = 6.71 → 42 / 43.5 = **0.97**.

**24. Why cosine instead of Euclidean distance?**
Cosine looks at the *pattern* (direction) of ratings, not their size. Two users with the same taste but a different
number of ratings still score as similar. It's also fast to compute for sparse data.

**25. What is mean-centering and why did you use it?**
Subtracting each user's average rating from their ratings. Then "liked more than usual" is positive and "less than usual"
is negative for everyone, which removes the strict-vs-generous bias. Opposite tastes get negative similarity.
(Applied to items, this is called *adjusted cosine similarity*.)

**26. How do you handle missing ratings (NaN) when computing similarity?**
We fill them with 0. After centering, 0 means "neutral", so unrated movies don't affect the similarity.

**27. Which function computes it?**
`sklearn.metrics.pairwise.cosine_similarity`, which returns the similarity of every pair of rows at once.

## E. Evaluation

**28. How did you evaluate the models?**
80/20 train-test split, stratified by user (`random_state=42`). We built the model from training data only, predicted
the 20% hidden ratings, and computed RMSE and MAE.

**29. What is data leakage? How did you avoid it?**
Leakage is when information from the test data leaks into training, which makes results look better than they really are.
We split **first**, and then built the matrix, user averages and similarities **only from the training ratings**.

**30. What is MAE?**
Mean Absolute Error = average of |actual − predicted|. Ours is 0.63, so predictions are off by about 0.6 stars on average.

**31. What is RMSE?**
Root Mean Squared Error = √(average of (actual − predicted)²). Squaring punishes big errors more. Ours is 0.83.

**32. Why is RMSE always ≥ MAE?**
Because squaring gives extra weight to large errors. If all errors are the same size, they're equal.

**33. What were your results?**
Item-based: RMSE 0.830, MAE 0.629. User-based: RMSE 0.844, MAE 0.640. Baseline (user average): RMSE 0.924, MAE 0.716.
Both methods beat the baseline by about 10%, and item-based is best.

**34. Why include a baseline?**
To prove the model actually learned something. If it can't beat "always guess the user's average", it's useless.

**35. Why does item-based perform better?**
Movies have many ratings each, so movie-to-movie similarities are reliable and stable. Two users often share only a few
movies, so user similarities are noisier.

**36. Why are only 15,281 of ~20,000 test ratings scored?**
Some test movies had fewer than 10 ratings in the training set, so they aren't in the model. A model can't predict an item it has never seen.

**37. What does `stratify=userId` do?**
It splits each user's ratings about 80/20, so every user appears in both train and test.

## F. Implementation and app

**38. Why Streamlit?**
It turns a Python script into an interactive web app with no HTML or JavaScript, which makes it ideal for data science demos.

**39. What does `@st.cache_resource` do?**
It remembers the trained model, so it's built once instead of on every click (Streamlit re-runs the script on each interaction).

**40. Why no movie posters?**
MovieLens has no images. Posters need a third-party API key and internet access, so we used genre-themed cards, which are reliable and fast.

**41. What is the cold-start problem?**
A new user (or movie) with no ratings has no similarities, so collaborative filtering can't recommend for them. A fix is
to recommend popular movies, or to use content-based filtering on genres.

**42. What are your project's limitations?**
Cold start; data only up to 2018; it only uses ratings (no genres or text) for predictions; similarity tables grow
quickly as users and movies increase.

**43. How could you improve it?**
A hybrid model (collaborative + genre-based), matrix factorisation (SVD), live rating input in the app, and posters via the TMDB API.

**44. What is the time complexity concern?**
The item similarity table is movies² (2,269² ≈ 5 million values). With millions of movies this becomes too large, so real
systems use approximate nearest neighbours or matrix factorisation.

**45. Is this supervised or unsupervised learning?**
Collaborative filtering (memory-based, as here) is usually treated as its own category. We predict known numeric ratings
(like regression) using similarity-based neighbours (like k-NN), so it's closest to **k-nearest-neighbours**.
