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

#mean_per_dim = embedding_matrix.mean(dim=0)
var_per_dim = embedding_matrix.var(dim=0, unbiased=False)
std_per_dim = embedding_matrix.std(dim=0, unbiased=False)

dim = 0
values = embedding_matrix[:, dim]
3
#print(mean_per_dim)
print(var_per_dim)
print(std_per_dim)

DIM = 1024


plt.figure(figsize=(8,5))

plt.hist(std_per_dim.numpy(), bins=100)

plt.title("Standard deviation Distribution per Embedding Dimension")
plt.xlabel("Standard deviation")
plt.ylabel("Count")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method", "desviacion_histogram.png"), dpi=300)
plt.close()

plt.figure(figsize=(8,5))

plt.hist(var_per_dim.numpy(), bins=100)

plt.title("Variance Distribution per Embedding Dimension")
plt.xlabel("Variance")
plt.ylabel("Count")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method", "variance_histogram.png"), dpi=300)
plt.close()

torch.save({
    "variance": var_per_dim,
    "std": std_per_dim
}, "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/embedding_stats_std_var.pt")

"""plt.figure()
plt.hist(var_per_dim.numpy(), bins=50)
plt.title("Histogram of Variance per Embedding Dimension")
plt.xlabel("Variance")
plt.ylabel("Frequency")
plt.savefig(os.path.join("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method", "variance_histogram.png"))
plt.close()"""

header = """program: /data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/train_mlp_1.py
method: bayes
entity: josue-moreno-espol
project: LLM_model_optimization_sonar_SPSA

metric:
  name: val_acc
  goal: maximize

parameters:

"""

command_block = """
command:
  - python
  - ${program}
  - ${args}
"""


with open("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/sweep_train_20_llm.yaml", "w") as f:
    f.write(header)

    for i in range(1, 20 + 1):
      
        sigma = std_per_dim[i-1].item()

        f.write(f"""  l_{i}:
    distribution: normal
    mu: 0
    sigma: 1

""")

    f.write(command_block)

print("sweep.yaml generado hasta x_1024")

