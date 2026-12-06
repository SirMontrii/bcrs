# SVD Matrix Factorization on Book-Crossing Dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split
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

# 2. Train-test split & mean-centered User-Item matrix
train, test = train_test_split(df, test_size=0.2, random_state=42)
R = train.pivot_table(index="userId", columns="bookId", values="rating")
global_mean = train["rating"].mean()

user_means = R.mean(axis=1)
R_centered = R.sub(user_means, axis=0).fillna(0).values

# 3. SVD evaluation function (clipped to 1.0 - 10.0 Book-Crossing scale)
def eval_svd(k):
    U, sigma, Vt = svds(R_centered, k=k)
    pred_mat = np.dot(np.dot(U, np.diag(sigma)), Vt) + user_means.values.reshape(-1, 1)
    pred_df = pd.DataFrame(np.clip(pred_mat, 1.0, 10.0), index=R.index, columns=R.columns)
    
    preds = [pred_df.loc[u, b] if (u in pred_df.index and b in pred_df.columns) else global_mean
             for u, b in zip(test["userId"], test["bookId"])]
    return np.sqrt(mean_squared_error(test["rating"], preds)), mean_absolute_error(test["rating"], preds), pred_df

# 4. Evaluate across different latent factor counts (k)
ks = [5, 10, 20, 30, 50]
rmses = []
for k in ks:
    rmse, mae, _ = eval_svd(k)
    rmses.append(rmse)
    print(f"k={k:2d} -> RMSE: {rmse:.4f} | MAE: {mae:.4f}")

# 5. Top-5 Predicted Books for sample user using best k
best_k = ks[np.argmin(rmses)]
_, _, best_pred = eval_svd(best_k)
u = R.index[0]
unseen = R.columns[R.loc[u].isna()]
top5 = best_pred.loc[u, unseen].sort_values(ascending=False).head(5)

print(f"\nBest k={best_k} | Top-5 Predicted Books for User {u}:")
for rank, (b_id, score) in enumerate(top5.items(), 1):
    print(f"  {rank}. {titles.get(b_id, b_id)} (Predicted Rating: {score:.2f})")

# 6. Plot RMSE vs Latent Factors (k)
plt.plot(ks, rmses, marker="o", color="teal")
plt.xlabel("Number of Latent Factors (k)")
plt.ylabel("Test RMSE")
plt.title("Book-Crossing: SVD Performance vs Latent Factors (k)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 3 - SVD Matrix Factorization on Book-Crossing):

1. Summary:
   Applied Truncated SVD to the mean-centered Book-Crossing User-Item rating matrix (1–10 scale)
   across k = [5, 10, 20, 30, 50] latent factors. Reconstructed ratings were shifted back by
   each user's mean and clipped to [1.0, 10.0], with RMSE vs. k plotted as a line graph.

2. Result & Analysis:
   - Best performance occurred at k=10 (RMSE: 1.6790, MAE: 1.2619), outperforming both
     User-Based CF (RMSE: 1.9234) and Item-Based CF (RMSE: 1.7274).
   - Increasing k to 20 and 50 raised RMSE to 1.6843, showing mild overfitting to sparse noise.
   - Generated realistic Top-5 predictions for User 2276 (e.g., 'Bleachers' at 8.16,
     'The Red Tent' at 8.14, 'Seabiscuit' at 8.13).

3. Discussion:
   SVD handles Book-Crossing's high sparsity better than neighborhood CF by projecting users
   and books into a compact low-rank latent space. Mean-centering before filling missing values
   with 0 prevents unobserved books from pulling predictions down toward zero.
"""
