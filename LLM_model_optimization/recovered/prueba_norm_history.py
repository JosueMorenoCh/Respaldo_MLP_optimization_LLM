from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import os
#import pandas as pd 
# -----------------------------
# CONFIG
# -----------------------------
INPUT_PATH = "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/Random English Sentences.txt"
#OUTPUT_IMAGE = "embedding_norm_histogram.png"
OUTPUT_DIR = "embedding_norm_histogram"
BATCH_SIZE = 64  # ajusta según tu GPU

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path(OUTPUT_DIR).mkdir(exist_ok=True)
# -----------------------------
# LOAD MODEL
# -----------------------------
t2vec_model = TextToEmbeddingModelPipeline(
    encoder="text_sonar_basic_encoder",
    tokenizer="text_sonar_basic_encoder"
)

# -----------------------------
# LOAD TEXTS
# -----------------------------
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    texts = [line.strip() for line in f if line.strip() != ""]

print("Total textos:", len(texts))

# -----------------------------
# COMPUTE NORMS
# -----------------------------
#all_norms = []

all_embeddings=[]

for i in range(0, len(texts), BATCH_SIZE):
    batch = texts[i:i + BATCH_SIZE]
    
    embeddings = t2vec_model.predict(batch, source_lang="eng_Latn")
    embeddings = embeddings.to(device)

    all_embeddings.append(embeddings.cpu())
    #norms = torch.norm(embeddings, p=2, dim=1)
    #all_norms.extend(norms.detach().cpu().numpy())

    print(f"Procesado batch {i//BATCH_SIZE + 1}")

# -----------------------------
# HISTOGRAM
# -----------------------------

embedding_matrix = torch.cat(all_embeddings, dim=0)  # shape: (N, 1024)
print("Shape final:", embedding_matrix.shape)

mean_per_dim = embedding_matrix.mean(dim=0)
var_per_dim = embedding_matrix.var(dim=0, unbiased=False)
std_per_dim = embedding_matrix.std(dim=0, unbiased=False)

dim = 0
values = embedding_matrix[:, dim]

print(mean_per_dim)
print(var_per_dim)
print(std_per_dim)
"""

manual_mean = values.sum() / values.shape[0]
manual_var = ((values - manual_mean) ** 2).sum() / values.shape[0]
manual_std = manual_var.sqrt()

print(manual_mean, manual_var, manual_std)

print("######################")
# -----------------------------
# GENERATE 1024 HISTOGRAMS
# -----------------------------
num_dims = embedding_matrix.shape[1]

percentile_data = []

for dim in range(num_dims):
    values = embedding_matrix[:, dim]

    p5 = torch.quantile(values, 0.05).item()
    p95 = torch.quantile(values, 0.95).item()

    percentile_data.append([dim, p5, p95])

    plt.figure()
    plt.hist(values.numpy(), bins=100)
    plt.axvline(
        p5,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"5th percentile = {p5:.4f}"
    )

    plt.axvline(
        p95,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"95th percentile = {p95:.4f}"
    )

    plt.title(f"Embedding Dimension {dim}")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.legend()

    plt.savefig(os.path.join(OUTPUT_DIR, f"dim_{dim}.png"), dpi=200)
    plt.close()

print(f"Se generaron {num_dims} histogramas en '{OUTPUT_DIR}'")


# Convertir a tensor
p5_all = torch.tensor([x[1] for x in percentile_data])
p95_all = torch.tensor([x[2] for x in percentile_data])

# Promedios globales
mean_p5 = p5_all.mean()
mean_p95 = p95_all.mean()

plt.figure()
plt.hist(p5_all.numpy(), bins=50)
plt.title("Distribution of 5th Percentiles Across Dimensions")
plt.xlabel("p5 value")
plt.ylabel("Frequency")

#plt.axvline(mean_p5.item(), color="red", linestyle="--", label=f"mean p5 = {mean_p5:.4f}")
#plt.legend()

plt.savefig(os.path.join(OUTPUT_DIR, "p5_distribution.png"), dpi=200)
plt.close()


plt.figure()
plt.hist(p95_all.numpy(), bins=50)
plt.title("Distribution of 95th Percentiles Across Dimensions")
plt.xlabel("p95 value")
plt.ylabel("Frequency")

#plt.axvline(mean_p95.item(), color="red", linestyle="--", label=f"mean p95 = {mean_p95:.4f}")
#plt.legend()

plt.savefig(os.path.join(OUTPUT_DIR, "p95_distribution.png"), dpi=200)
plt.close()

print("Histogramas globales de percentiles guardados")

print("Promedio global p5 :", mean_p5.item())
print("Promedio global p95:", mean_p95.item())
# -----------------------------
# SAVE PERCENTILES TO CSV
# -----------------------------
#df = pd.DataFrame(percentile_data, columns=["dimension", "p5", "p95"])
#df.to_csv(os.path.join(OUTPUT_DIR, "percentiles_summary.csv"), index=False)

#print("Percentiles guardados en percentiles_summary.csv")

# -----------------------------
# PERCENTILES VS DIMENSION
# -----------------------------

dims = list(range(num_dims))

# ----- P5 -----
plt.figure(figsize=(12,6))
plt.scatter(dims, p5_all.numpy(), s=8)
plt.title("P5 vs Embedding Dimension")
plt.xlabel("Dimension")
plt.ylabel("5th Percentile Value")

plt.axhline(mean_p5.item(), color="red", linestyle="--", label=f"mean p5 = {mean_p5:.4f}")
plt.legend()

plt.savefig(os.path.join(OUTPUT_DIR, "p5_vs_dimension.png"), dpi=200)
plt.close()


# ----- P95 -----
plt.figure(figsize=(12,6))
plt.scatter(dims, p95_all.numpy(), s=8)
plt.title("P95 vs Embedding Dimension")
plt.xlabel("Dimension")
plt.ylabel("95th Percentile Value")

plt.axhline(mean_p95.item(), color="red", linestyle="--", label=f"mean p95 = {mean_p95:.4f}")
plt.legend()

plt.savefig(os.path.join(OUTPUT_DIR, "p95_vs_dimension.png"), dpi=200)
plt.close()

print("Gráficas p5 y p95 vs dimensión guardadas")


plt.figure()
plt.hist(all_norms, bins=50)
plt.xlabel("Embedding L2 Norm")
plt.ylabel("Frequency")
plt.title("Distribution of SONAR Embedding Norms")

plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")
plt.close()

print(f"Histograma guardado en: {OUTPUT_IMAGE}")
"""
