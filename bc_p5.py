# Build a content-based recommender system using item features (title, author, publisher) and evaluate using cosine similarity.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load book metadata (subset of 5000 unique titles for fast TF-IDF)
books = pd.read_csv("BX-Books.csv", sep=";", encoding="latin-1", on_bad_lines="skip", low_memory=False)
books = books.rename(columns={"Book-Title": "title", "Book-Author": "author", "Publisher": "publisher"})
books = books.drop_duplicates("title").head(5000).reset_index(drop=True)

# 2. Combine title, author, and publisher into a single text feature
books["features"] = (books["title"].fillna("") + " " +
                     books["author"].fillna("") + " " +
                     books["publisher"].fillna(""))

# 3. Compute TF-IDF feature matrix
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(books["features"])

# 4. Recommend Top-5 similar books using Cosine Similarity
def recommend(book_idx, top_n=5):
    sim_scores = cosine_similarity(tfidf_matrix[book_idx], tfidf_matrix).flatten()
    top_indices = np.argsort(sim_scores)[::-1][1 : top_n + 1]
    recs = books.iloc[top_indices][["title", "author"]].copy()
    recs["similarity"] = sim_scores[top_indices]
    return recs

# 5. Run recommendation for a sample book & evaluate average Cosine Similarity
target_idx = 0
target_title = books.loc[target_idx, "title"]
recs = recommend(target_idx, top_n=5)
avg_sim = recs["similarity"].mean()

print(f"Top-5 Content-Based Recommendations for '{target_title}':")
for rank, row in enumerate(recs.itertuples(), 1):
    print(f"  {rank}. {row.title} | Author: {row.author} (Cosine Sim: {row.similarity:.4f})")
print(f"\nAverage Top-5 Cosine Similarity: {avg_sim:.4f}")

# 6. Plot Horizontal Bar Chart of Top-5 Similarity Scores
plt.figure(figsize=(8, 4))
plt.barh(recs["title"][::-1], recs["similarity"][::-1], color="mediumseagreen")
plt.xlabel("Cosine Similarity Score")
plt.title(f"Top-5 Content-Based Books for '{target_title[:30]}'")
plt.xlim(0, 1.0)
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 5 - Content-Based Filtering on Book-Crossing):

1. Summary:
   Built a Content-Based Recommender on 5,000 unique Book-Crossing titles by combining
   Book-Title, Book-Author, and Publisher into a TF-IDF feature matrix and ranking items
   via Cosine Similarity, visualized with a horizontal bar chart.

2. Result & Analysis:
   - Target Book: 'Classical Mythology'
   - Top-5 Matches: 'How Not to Say What You Mean' (0.2934), 'No Name (World's Classics)'
     (0.2902), 'Julius Caesar' (0.2878), 'Persuasion' (0.2861), and 'Cranford' (0.2689).
   - Average Top-5 Cosine Similarity: 0.2853.

3. Discussion:
   Because Book-Crossing lacks explicit genre or tag columns, TF-IDF relies on title keywords,
   author names, and publishers (matching classic Oxford/World's Classics editions here).
   This yields lower cosine scores than MovieLens genres, but still solves the new-item
   cold-start problem without needing user ratings.
"""
