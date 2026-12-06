# Item-Based CF vs User-Based CF on Book-Crossing Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load explicit ratings & book titles
df = pd.read_csv("BX-Book-Ratings.csv", sep=";", encoding="latin-1")
df = df.rename(columns={"User-ID": "userId", "ISBN": "bookId", "Book-Rating": "rating"})
df = df[df["rating"] > 0]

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

# 3. Compute User-User and Item-Item Cosine Similarity
user_sim = pd.DataFrame(cosine_similarity(R_filled), index=R.index, columns=R.index)
item_sim = pd.DataFrame(cosine_similarity(R_filled.T), index=R.columns, columns=R.columns)

# 4. Prediction functions
def pred_user(u, b):
    if u not in R.index or b not in R.columns: return global_mean
    r = R[b].dropna()
    s = user_sim.loc[u, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

def pred_item(u, b):
    if u not in R.index or b not in R.columns: return global_mean
    r = R.loc[u].dropna()
    s = item_sim.loc[b, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

# 5. Evaluate both models
u_preds = [pred_user(u, b) for u, b in zip(test["userId"], test["bookId"])]
i_preds = [pred_item(u, b) for u, b in zip(test["userId"], test["bookId"])]

u_rmse, u_mae = np.sqrt(mean_squared_error(test["rating"], u_preds)), mean_absolute_error(test["rating"], u_preds)
i_rmse, i_mae = np.sqrt(mean_squared_error(test["rating"], i_preds)), mean_absolute_error(test["rating"], i_preds)

print(f"User-Based CF -> RMSE: {u_rmse:.4f} | MAE: {u_mae:.4f}")

print(f"Item-Based CF -> RMSE: {i_rmse:.4f} | MAE: {i_mae:.4f}\n")

# 6. Top-5 Item-Based Recommendations
u = R.index[0]
unseen = R.columns[R.loc[u].isna() & (R.count() >= 5)]
recs = sorted([(b, pred_item(u, b)) for b in unseen], key=lambda x: x[1], reverse=True)[:5]

print(f"Top-5 Item-Based Recommended Books for User {u}:")
for rank, (b_id, score) in enumerate(recs, 1):
    print(f"  {rank}. {titles.get(b_id, b_id)} (Predicted Rating: {score:.2f})")

# 7. Plot Comparison Bar Chart
metrics = ["RMSE", "MAE"]
x = np.arange(len(metrics))
plt.bar(x - 0.18, [u_rmse, u_mae], width=0.35, label="User-Based CF", color="steelblue")
plt.bar(x + 0.18, [i_rmse, i_mae], width=0.35, label="Item-Based CF", color="darkorange")
plt.xticks(x, metrics)
plt.ylabel("Error (Lower is Better)")
plt.title("Book-Crossing: User-Based vs Item-Based CF")
plt.legend()
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 2 - Item-Based vs User-Based CF on Book-Crossing):

1. Summary:
   Implemented Item-Based Collaborative Filtering by computing Cosine Similarity across
   book vectors (R.T) and compared its performance against User-Based CF on the same 20%
   Book-Crossing test split, visualized using a grouped bar chart.

2. Result & Analysis:
   - User-Based CF -> RMSE: 1.9234 | MAE: 1.5164
   - Item-Based CF -> RMSE: 1.7274 | MAE: 1.2779
   - Item-Based CF reduced RMSE by ~0.20 and MAE by ~0.24, recommending relevant fiction
     titles for User 2276 (e.g., 'Outlander', 'Animal Dreams', 'Year of Wonders').

3. Discussion:
   Item-Based CF clearly outperforms User-Based CF on sparse datasets like Book-Crossing
   because book-to-book co-rating patterns are more stable and consistent than individual
   user preferences. It is also more scalable in production since item similarities can
   be precomputed offline.
"""
