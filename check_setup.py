"""
check_setup.py - Quick test that every CineMatch library works.

Run it with:   python check_setup.py
Each test prints a tiny example of what the library does.
"""

print("Checking CineMatch libraries...\n")

# 1. pandas - works with tables (called "DataFrames")
import pandas as pd
ratings = pd.read_csv("data/ratings.csv")            # load the CSV into a table
print(f"pandas {pd.__version__:10} -> loaded {len(ratings):,} ratings")

# 2. numpy - fast maths on lists of numbers (called "arrays")
import numpy as np
scores = np.array([4.0, 3.5, 5.0])
print(f"numpy {np.__version__:11} -> mean of {scores.tolist()} = {scores.mean():.2f}")

# 3. matplotlib - draws charts
import matplotlib
matplotlib.use("Agg")       # "Agg" = draw without opening a window (good for testing)
import matplotlib.pyplot as plt
print(f"matplotlib {matplotlib.__version__:6} -> ready to draw charts")

# 4. seaborn - nicer-looking statistical charts on top of matplotlib
import seaborn as sns
print(f"seaborn {sns.__version__:9} -> ready")

# 5. scikit-learn - machine learning tools (we use cosine similarity)
import sklearn
from sklearn.metrics.pairwise import cosine_similarity
user_a = [[5, 4, 0]]        # User A's ratings for 3 movies
user_b = [[4, 5, 0]]        # User B's ratings for the same 3 movies
sim = cosine_similarity(user_a, user_b)[0][0]
print(f"scikit-learn {sklearn.__version__:4} -> similarity of A and B = {sim:.2f}")

# 6. plotly - interactive charts (hover / zoom) for the web app
import plotly
print(f"plotly {plotly.__version__:10} -> ready")

# 7. streamlit - builds the web app
import streamlit as st
print(f"streamlit {st.__version__:7} -> ready")

print("\nAll libraries are working!")
