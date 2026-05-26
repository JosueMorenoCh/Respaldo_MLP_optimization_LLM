from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
import torch
import joblib
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# SONAR ENCODER
# ============================================================

t2vec_model = TextToEmbeddingModelPipeline(
    encoder="text_sonar_basic_encoder",
    tokenizer="text_sonar_basic_encoder"
)

# ============================================================
# LEER TODAS LAS LINEAS
# ============================================================

sentences = []

with open(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/sentences.txt",
    "r"
) as file:

    for linea in file:
        line = linea.strip()

        if line:
            sentences.append(line)

print(f"Total sentences: {len(sentences)}")


# ============================================================
# GENERAR EMBEDDINGS
# ============================================================

embeddings = t2vec_model.predict(
    sentences,
    source_lang="eng_Latn"
)

print("Embeddings shape:", embeddings.shape)
# [N, 1024]


# ============================================================
# NORMA L2
# ============================================================

norms = torch.norm(embeddings, p=2, dim=1)

print("Norm mean:", norms.mean())
print("Norm std:", norms.std())


# ============================================================
# GUARDAR EMBEDDINGS
# ============================================================

SAVE_PATH = "embeddings_sonar.pt"

torch.save({
    "sentences": sentences,
    "embeddings": embeddings.cpu()
}, SAVE_PATH)

print(f"Saved to {SAVE_PATH}")


# ============================================================
# PCA
# ============================================================

X = embeddings.cpu().numpy()

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

print("Explained variance ratio:")
print(pca.explained_variance_ratio_)


# ============================================================
# PLOT
# ============================================================

plt.figure(figsize=(8,8))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    alpha=0.7
)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("SONAR Embeddings PCA")

# Guardar figura
plt.savefig("pca_sonar_embeddings.png", dpi=300, bbox_inches="tight")

plt.close()

print("Figura guardada en: pca_sonar_embeddings.png")


# ============================================================
# PCA CON 85% DE VARIANZA
# ============================================================

pca_85 = PCA(n_components=20)

X_reduced = pca_85.fit_transform(X)

print("Original dim:", X.shape[1])
print("Reduced dim:", X_reduced.shape[1])

print("Explained variance:")
print(np.sum(pca_85.explained_variance_ratio_))

"""PCA_SAVE_PATH = "pca_85_variance.joblib"

joblib.dump(pca_85, PCA_SAVE_PATH)

print(f"PCA model saved to: {PCA_SAVE_PATH}")

# ============================================================
# NUEVO TEXTO
# ============================================================

new_text = [
    "Decompose the text into positive, negative, and neutral signals. Weigh conflicting cues carefully before reaching a classification."
]

# embedding SONAR
new_embedding = t2vec_model.predict(
    new_text,
    source_lang="eng_Latn"
)

print("New embedding shape:", new_embedding.shape)


# ============================================================
# REDUCCION PCA DEL NUEVO EMBEDDING
# ============================================================

new_embedding_np = new_embedding.cpu().numpy()

new_embedding_reduced = pca_85.transform(new_embedding_np)

print("Reduced embedding shape:")
print(new_embedding_reduced.shape)


# ============================================================
# INVERSE TRANSFORM (RECONSTRUCCION)
# ============================================================

new_embedding_reconstructed = pca_85.inverse_transform(
    new_embedding_reduced
)

print("Reconstructed embedding shape:")
print(new_embedding_reconstructed.shape)


# ============================================================
# COMPARACION ORIGINAL VS RECONSTRUIDO
# ============================================================

original = new_embedding_np
reconstructed = new_embedding_reconstructed

# ------------------------------------------------------------
# COSINE SIMILARITY
# ------------------------------------------------------------

dot_product = np.sum(original * reconstructed)

norm_original = np.linalg.norm(original)
norm_reconstructed = np.linalg.norm(reconstructed)

cosine_similarity = dot_product / (
    norm_original * norm_reconstructed
)

print("\nCosine Similarity:")
print(cosine_similarity)


SAVE_PATH = "embeddings_recons.pt"

torch.save({
    "embeddings": torch.tensor(new_embedding_reconstructed)
}, SAVE_PATH)"""
