import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

X = train_dataset.emb.numpy()
y = train_dataset.label.numpy()

for c in range(5):
    idx = np.where(y == c)[0]
    sims = cosine_similarity(X[idx][:10], X[idx][:10])
    print(f"Clase {c} sim media:", sims.mean())
