# Implement a hybrid recommender system combining collaborative and content-based approaches and evaluate improvements.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load explicit ratings & book metadata
df = pd.read_csv("BX-Book-Ratings.csv", sep=";", encoding="latin-1")
df = df.rename(columns={"User-ID": "userId", "ISBN": "bookId", "Book-Rating": "rating"})
df = df[df["rating"] > 0]

top_u = df["userId"].value_counts().head(300).index
top_b = df["bookId"].value_counts().head(400).index
df = df[df["userId"].isin(top_u) & df["bookId"].isin(top_b)]

books = pd.read_csv("BX-Books.csv", sep=";", encoding="latin-1", on_bad_lines="skip", low_memory=False)
books = books.drop_duplicates("ISBN").set_index("ISBN")

# 2. Train-test split & User-Item matrix
train, test = train_test_split(df, test_size=0.2, random_state=42)
R = train.pivot_table(index="userId", columns="bookId", values="rating")
global_mean = train["rating"].mean()

# 3. Collaborative Filtering (Item-Item Cosine Similarity)
cf_sim = pd.DataFrame(cosine_similarity(R.fillna(0).T), index=R.columns, columns=R.columns)

# 4. Content-Based Filtering (TF-IDF on Title + Author + Publisher aligned to R.columns)
meta = books.reindex(R.columns).fillna("")
feat_text = meta["Book-Title"] + " " + meta["Book-Author"] + " " + meta["Publisher"]
tfidf_mat = TfidfVectorizer(stop_words="english").fit_transform(feat_text)
cb_sim = pd.DataFrame(cosine_similarity(tfidf_mat), index=R.columns, columns=R.columns)

# 5. Similarity-weighted predictor
def predict(u, b, sim_mat):
    if u not in R.index or b not in R.columns: return global_mean
    r = R.loc[u].dropna()
    s = sim_mat.loc[b, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

# 6. Evaluate Content-Based, Collaborative, and Weighted Hybrid
cf_preds = np.array([predict(u, b, cf_sim) for u, b in zip(test["userId"], test["bookId"])])
cb_preds = np.array([predict(u, b, cb_sim) for u, b in zip(test["userId"], test["bookId"])])
alpha = 0.7
hyb_preds = alpha * cf_preds + (1 - alpha) * cb_preds

models = {"Content-Based": cb_preds, "Collaborative (CF)": cf_preds, f"Hybrid (a={alpha})": hyb_preds}
rmses = []
for name, preds in models.items():
    rmse = np.sqrt(mean_squared_error(test["rating"], preds))
    mae = mean_absolute_error(test["rating"], preds)
    rmses.append(rmse)
    print(f"{name:18s} -> RMSE: {rmse:.4f} | MAE: {mae:.4f}")

# 7. Top-5 Hybrid Recommendations for sample user
u = R.index[0]
unseen = R.columns[R.loc[u].isna() & (R.count() >= 5)]
recs = sorted([(b, alpha * predict(u, b, cf_sim) + (1 - alpha) * predict(u, b, cb_sim)) for b in unseen],
              key=lambda x: x[1], reverse=True)[:5]

print(f"\nTop-5 Hybrid Recommended Books for User {u}:")
for rank, (b_id, score) in enumerate(recs, 1):
    title = books.loc[b_id, "Book-Title"] if b_id in books.index else b_id
    print(f"  {rank}. {title} (Predicted Rating: {score:.2f})")

# 8. Plot RMSE Comparison Bar Chart
plt.bar(models.keys(), rmses, color=["coral", "steelblue", "mediumseagreen"], width=0.5)
plt.ylabel("Test RMSE (Lower is Better)")
plt.title("Book-Crossing: Content-Based vs CF vs Hybrid")
plt.ylim(min(rmses) - 0.1, max(rmses) + 0.1)
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 6 - Hybrid Recommender on Book-Crossing):

1. Summary:
   Combined Item-Based Collaborative Filtering (rating similarity) and Content-Based
   Filtering (TF-IDF on Title + Author + Publisher) using weighted hybridization
   (r_hat = 0.7 * CF + 0.3 * CB) on the same 20% Book-Crossing test split.

2. Result & Analysis:
   - Content-Based      -> RMSE: 1.8089 | MAE: 1.3208
   - Collaborative (CF) -> RMSE: 1.7274 | MAE: 1.2779
   - Hybrid (a=0.7)     -> RMSE: 1.6886 | MAE: 1.2525
   - Hybrid achieved the lowest error on both metrics, reducing RMSE by ~0.04 over CF and
     ~0.12 over Content-Based, as shown in the comparison bar chart.

3. Discussion:
   Blending collaborative co-rating patterns with book metadata compensates for Book-Crossing's
   high sparsity and improves rating accuracy over either standalone model while mitigating
   cold-start limitations.
"""
