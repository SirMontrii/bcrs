# Graph-Based Recommender System (LightGCN) on Book-Crossing Dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

torch.manual_seed(42)
np.random.seed(42)

# 1. Load positive interactions (rating >= 7 on 1-10 scale) for top 50 users & top 80 books
df = pd.read_csv("BX-Book-Ratings.csv", sep=";", encoding="latin-1")
df = df.rename(columns={"User-ID": "userId", "ISBN": "bookId", "Book-Rating": "rating"})
df = df[df["rating"] >= 7]

books = pd.read_csv("BX-Books.csv", sep=";", encoding="latin-1", on_bad_lines="skip", low_memory=False)
titles = books.drop_duplicates("ISBN").set_index("ISBN")["Book-Title"]

top_u = df["userId"].value_counts().head(50).index
top_b = df["bookId"].value_counts().head(80).index
df = df[df["userId"].isin(top_u) & df["bookId"].isin(top_b)].copy()

u2idx = {u: i for i, u in enumerate(df["userId"].unique())}
b2idx = {b: i for i, b in enumerate(df["bookId"].unique())}
idx2b = {i: b for b, i in b2idx.items()}
df["u"], df["b"] = df["userId"].map(u2idx), df["bookId"].map(b2idx)
num_u, num_b = len(u2idx), len(b2idx)

# 2. Analyse User-Item Interaction Patterns
print("=== Book-Crossing Graph Interaction Analysis ===")
print(f"Users: {num_u} | Books: {num_b} | Positive Interactions (Edges): {len(df)}")
print(f"Avg Books/User: {len(df)/num_u:.2f} | Avg Users/Book: {len(df)/num_b:.2f}")
hub_isbn = df["bookId"].value_counts().index[0]
print(f"Most Connected Hub Book: {titles.get(hub_isbn, hub_isbn)} ({df['bookId'].value_counts().iloc[0]} users)\n")

# 3. Train-Test split & normalized bipartite adjacency matrix
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
N = num_u + num_b
A = np.zeros((N, N), dtype=np.float32)
for u, b in zip(train_df["u"], train_df["b"]):
    A[u, num_u + b] = 1.0
    A[num_u + b, u] = 1.0

deg = A.sum(axis=1)
# d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
d_inv_sqrt = np.where(deg > 0, np.power(np.where(deg > 0, deg, 1.0), -0.5), 0.0)
A_norm = torch.tensor(d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :], dtype=torch.float32)

# 4. 2-Layer LightGCN Model
class LightGCN(nn.Module):
    def __init__(self, num_nodes, emb_dim=32):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def forward(self, A_norm):
        e0 = self.emb.weight
        e1 = torch.mm(A_norm, e0)
        e2 = torch.mm(A_norm, e1)
        return (e0 + e1 + e2) / 3.0

model = LightGCN(N)
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# 5. Train with BPR Loss
u_train = torch.tensor(train_df["u"].values, dtype=torch.long)
pos_b = torch.tensor(train_df["b"].values, dtype=torch.long)
losses = []

for epoch in range(60):
    model.train()
    optimizer.zero_grad()
    embs = model(A_norm)
    u_emb, b_emb = embs[:num_u], embs[num_u:]
    
    neg_b = torch.randint(0, num_b, (len(u_train),))
    pos_scores = (u_emb[u_train] * b_emb[pos_b]).sum(dim=1)
    neg_scores = (u_emb[u_train] * b_emb[neg_b]).sum(dim=1)
    
    loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

# 6. Evaluate Link Prediction AUC (sampling strictly unseen negative books)
model.eval()
with torch.no_grad():
    embs = model(A_norm)
    u_emb, b_emb = embs[:num_u], embs[num_u:]
    u_test = torch.tensor(test_df["u"].values, dtype=torch.long)
    b_test = torch.tensor(test_df["b"].values, dtype=torch.long)
    
    seen_all = df.groupby("u")["b"].apply(set).to_dict()
    neg_test = torch.tensor([np.random.choice([b for b in range(num_b) if b not in seen_all[u]])
                             for u in test_df["u"]], dtype=torch.long)
    
    pos_s = (u_emb[u_test] * b_emb[b_test]).sum(dim=1).numpy()
    neg_s = (u_emb[u_test] * b_emb[neg_test]).sum(dim=1).numpy()
    auc = roc_auc_score(np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))]),
                        np.concatenate([pos_s, neg_s]))

print(f"GNN (LightGCN) Test ROC-AUC: {auc:.4f}\n")

# 7. Top-5 Recommended Books for Sample User 0
seen = set(train_df[train_df["u"] == 0]["b"])
scores = (u_emb[0] @ b_emb.T).numpy()
unseen_recs = sorted([(b, scores[b]) for b in range(num_b) if b not in seen], key=lambda x: x[1], reverse=True)[:5]

print("Top-5 GNN Recommended Books for Sample User 0:")
for rank, (b_idx, sc) in enumerate(unseen_recs, 1):
    print(f"  {rank}. {titles.get(idx2b[b_idx], idx2b[b_idx])} (Affinity Score: {sc:.2f})")

# 8. Plot Bipartite Subgraph & BPR Loss Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
G = nx.Graph()
sub = train_df[train_df["u"] < 4].groupby("u").head(3)
u_nodes = [f"U{u}" for u in sub["u"].unique()]
b_nodes = [f"B{b}" for b in sub["b"].unique()]
G.add_nodes_from(u_nodes, bipartite=0)
G.add_nodes_from(b_nodes, bipartite=1)
G.add_edges_from([(f"U{u}", f"B{b}") for u, b in zip(sub["u"], sub["b"])])

pos = {n: (0, i) for i, n in enumerate(u_nodes)}
pos.update({n: (1, i * (len(u_nodes) / max(len(b_nodes), 1))) for i, n in enumerate(b_nodes)})
nx.draw(G, pos, ax=ax1, with_labels=True, node_size=600, font_size=8,
        node_color=["steelblue" if n.startswith("U") else "darkorange" for n in G.nodes()])
ax1.set_title("Sample User-Book Bipartite Graph")

ax2.plot(range(1, 61), losses, color="darkgreen")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("BPR Loss")
ax2.set_title("LightGCN Training Loss")
ax2.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 8 - Graph-Based LightGCN on Book-Crossing):

1. Summary:
   Modeled positive Book-Crossing interactions (rating >= 7) as a bipartite graph (42 users,
   78 books, 298 edges) and trained a 2-layer LightGCN with BPR loss for 60 epochs to learn
   node embeddings and analyze interaction patterns.

2. Result & Analysis:
   - Interaction Patterns: Users averaged 7.10 liked books and books averaged 3.82 users,
     with 'Harry Potter and the Sorcerer's Stone' acting as the main hub (11 users).
   - Test ROC-AUC: 0.5222 | BPR Training Loss dropped from ~0.69 to ~0.12.
   - Top-5 recommendations for Sample User 0 included 'The Pelican Brief' (0.26) and
     'Girl with a Pearl Earring' (0.24).

3. Discussion:
   Compared to MovieLens (2,167 edges, AUC 0.6827), Book-Crossing's extreme sparsity (298
   edges) limits 2-hop neighborhood overlap, leading to lower test AUC and faster training
   overfitting. LightGCN still captures graph structure and hub connectivity cleanly.
"""
