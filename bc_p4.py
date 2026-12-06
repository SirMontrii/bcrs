# Non-Negative Matrix Factorization (NMF) on Book-Crossing Dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF

# 1. Load explicit ratings & book titles
df = pd.read_csv("BX-Book-Ratings.csv", sep=";", encoding="latin-1")
df = df.rename(columns={"User-ID": "userId", "ISBN": "bookId", "Book-Rating": "rating"})
df = df[df["rating"] > 0]

top_u = df["userId"].value_counts().head(300).index
top_b = df["bookId"].value_counts().head(400).index
df = df[df["userId"].isin(top_u) & df["bookId"].isin(top_b)]

books = pd.read_csv("BX-Books.csv", sep=";", encoding="latin-1", on_bad_lines="skip", low_memory=False)
titles = books.drop_duplicates("ISBN").set_index("ISBN")["Book-Title"]

R = df.pivot_table(index="userId", columns="bookId", values="rating").fillna(0)

# 2. Fit NMF model (max_iter=1000 avoids ConvergenceWarning)
nmf = NMF(n_components=8, init="nndsvda", random_state=42, max_iter=1000)
W = nmf.fit_transform(R.values)
H = nmf.components_
print(f"NMF Reconstruction Error (Frobenius): {nmf.reconstruction_err_:.4f}\n")

# 3. Top-5 Recommendations for sample user
pred_df = pd.DataFrame(np.dot(W, H), index=R.index, columns=R.columns)
u = R.index[0]
unseen = R.columns[R.loc[u] == 0]
top5 = pred_df.loc[u, unseen].sort_values(ascending=False).head(5)

print(f"Top-5 NMF Recommendations for User {u}:")
for rank, (b_id, score) in enumerate(top5.items(), 1):
    print(f"  {rank}. {titles.get(b_id, b_id)} (Predicted Score: {score:.2f})")

# 4. Analyse Latent Factors (Top 3 books per factor)
print("\nLatent Factor Analysis (Top 3 Books per Factor):")
for f in range(3):
    top_idx = np.argsort(H[f])[::-1][:3]
    names = [str(titles.get(R.columns[i], R.columns[i])) for i in top_idx]
    print(f"  Factor {f+1}: {', '.join(names)}")

# 5. Plot Heatmap of first 10 books across Latent Factors
plt.figure(figsize=(8, 4))
plt.imshow(H[:, :10], aspect="auto", cmap="YlOrRd")
plt.colorbar(label="Factor Weight")
plt.xlabel("Sample Book Index (First 10 Books)")
plt.ylabel("Latent Factor")
plt.title("Book-Crossing: NMF Latent Factor Weights")
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 4 - NMF & Latent Factors on Book-Crossing):

1. Summary:
   Applied Non-Negative Matrix Factorization (NMF, k=8, NNDSVDA init) to decompose the
   non-negative Book-Crossing rating matrix into User-Factor (W) and Factor-Item (H) matrices
   (W >= 0, H >= 0), and visualized item factor weights with a heatmap.

2. Result & Analysis:
   - Top-5 recommendations for User 2276 showed strong author/genre coherence, recommending
     multiple John Grisham legal thrillers ('A Time to Kill', 'The Pelican Brief', 'The Client').
   - Latent Factor Analysis clearly separated themes: Factor 2 grouped the 'Stephanie Plum'
     mystery series ('High Five', 'Seven Up', 'Hot Six') together.
   - The heatmap confirms sparse, purely additive factor weights (mostly near 0 with distinct
     peaks up to ~3.5).

3. Discussion:
   Because NMF restricts W and H to non-negative values, its latent factors are far more
   human-interpretable than SVD's. Note that predicted scores (0.44–0.56) are lower than
   explicit 1–10 ratings because missing entries were filled with 0; they are used for
   Top-N ranking rather than direct rating estimation.
"""
