# User-Based Collaborative Filtering on Book-Crossing Dataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load explicit ratings (1-10) & book titles
df = pd.read_csv("BX-Book-Ratings.csv", sep=";", encoding="latin-1")
df = df.rename(columns={"User-ID": "userId", "ISBN": "bookId", "Book-Rating": "rating"})
df = df[df["rating"] > 0]

# Keep active users & popular books to reduce extreme sparsity
top_u = df["userId"].value_counts().head(300).index
top_b = df["bookId"].value_counts().head(400).index
df = df[df["userId"].isin(top_u) & df["bookId"].isin(top_b)]

books = pd.read_csv("BX-Books.csv", sep=";", encoding="latin-1", on_bad_lines="skip", low_memory=False)
titles = books.drop_duplicates("ISBN").set_index("ISBN")["Book-Title"]

# 2. Train-test split & User-Item matrix
train, test = train_test_split(df, test_size=0.2, random_state=42)
R = train.pivot_table(index="userId", columns="bookId", values="rating")
R_filled = R.fillna(0)
global_mean = train["rating"].mean()

# 3. Compute User-User Cosine Similarity
user_sim = pd.DataFrame(cosine_similarity(R_filled), index=R.index, columns=R.index)

# 4. Predict rating using weighted average of similar users
def predict_user(u, b):
    if u not in R.index or b not in R.columns: return global_mean
    r = R[b].dropna()
    s = user_sim.loc[u, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

# 5. Evaluate on test set
preds = [predict_user(u, b) for u, b in zip(test["userId"], test["bookId"])]
rmse = np.sqrt(mean_squared_error(test["rating"], preds))
mae = mean_absolute_error(test["rating"], preds)
print(f"User-Based CF (Book-Crossing) -> RMSE: {rmse:.4f} | MAE: {mae:.4f}\n")

# 6. Top-5 Recommendations for a sample user
u = R.index[0]
unseen = R.columns[R.loc[u].isna() & (R.count() >= 5)]
recs = sorted([(b, predict_user(u, b)) for b in unseen], key=lambda x: x[1], reverse=True)[:5]

print(f"Top-5 Recommended Books for User {u}:")
for rank, (b_id, score) in enumerate(recs, 1):
    print(f"  {rank}. {titles.get(b_id, b_id)} (Predicted Rating: {score:.2f})")



"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 1 - User-Based CF on Book-Crossing):

1. Summary:
   Implemented User-Based Collaborative Filtering on explicit Book-Crossing ratings (1–10 scale)
   filtered to the top 300 active users and 400 popular books. Pairwise User-User Cosine
   Similarity was used to predict unseen book ratings via a similarity-weighted average.

2. Result & Analysis:
   - Test RMSE: 1.9234 | Test MAE: 1.5164 (on a 1–10 scale, ~15–19% error).
   - Top-5 recommendations for User 2276 (e.g., 'Animal Farm', 'Like Water for Chocolate')
     all received a predicted rating of 10.00.

3. Discussion:
   Book-Crossing is much sparser than MovieLens and heavily skewed toward high explicit
   ratings (8–10), which explains why top predicted scores cluster at 10.00 when similar
   neighbors rate a book highly. While User-Based CF captures shared reading tastes, it
   suffers from data sparsity and cold-start fallback to the global mean.
"""
