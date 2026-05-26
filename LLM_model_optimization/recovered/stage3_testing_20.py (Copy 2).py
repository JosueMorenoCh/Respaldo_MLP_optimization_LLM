import os
from pathlib import Path
import torch
import torch.nn as nn
import json
import random
import numpy as np
from scipy.optimize import minimize
from datetime import datetime

import wandb
import shutil

ENTITY = "josue-moreno-espol"
PROJECT = "LLM_model_optimization"
SAVE_DIR = Path("./checkpoints")
OUT = SAVE_DIR / "BEST_GLOBAL_MLP.pth"

def read_seed_prompt(path):
    if not path.exists():
        return 0
    try:
        content = path.read_text().strip()
        if content == "":
            return 0
        return int(content)
    except Exception:
        return 0

def write_global_best(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{value}\n")

JSON_PATH = "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/test_20.json"

FINAL_JSON_PATH = "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_recopilation_sonar_spsa_220526_20.json"

now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

class MLP(nn.Module):
    def __init__(self, embed_dim, num_layers, width, width_decay_factor, num_classes, dropout):
        super().__init__()
        layers = []
        in_dim = embed_dim

        for i in range(num_layers):
            out_dim = int(width * (width_decay_factor ** i))
            out_dim = max(4, out_dim)  # evita capas demasiado pequeñas

            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            in_dim = out_dim

        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


device = "cuda"

ckpt = torch.load(f"/data/VLM/Test_VLMs_FruVer/checkpoints/best_mlp_full_20.pth", map_location=device)

model_cfg = ckpt["model_config"]
train_cfg = ckpt["train_config"]
data_cfg = ckpt["data_config"]

best_acc = ckpt.get("best_last_acc", None)
val_acc =ckpt.get("val_acc",None)

print(val_acc)

model = MLP(**model_cfg)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device)
model.eval()

criterion = nn.CrossEntropyLoss()

total_loss = 0.0
total_correct = 0
total_samples = 0

data = torch.load("embeddings.pt")

embeddings = data["embeddings"].to("cuda")

with open(JSON_PATH, "r") as f:
    for line in f:
        if not line.strip():
            continue

        obj = json.loads(line)

        emb = torch.tensor(obj["embedding"], dtype=torch.float32).unsqueeze(0).to(device)
        label = torch.tensor([obj["class"]], dtype=torch.long).to(device)

        with torch.no_grad():
            logits = model(emb)
            loss = criterion(logits, label)

            pred = logits.argmax(dim=1)

        total_loss += loss.item()
        total_correct += (pred == label).sum().item()
        total_samples += 1


# ===============================
# RESULTADOS
# ===============================
avg_loss = total_loss / total_samples
accuracy = total_correct / total_samples

print("-" * 40)
print(f"Samples evaluados : {total_samples}")
print(f"Loss promedio     : {avg_loss:.6f}")
print(f"Accuracy          : {accuracy:.4f}")
print("-" * 40)

results = {
    "test_loss": float(avg_loss),
    "test_accuracy": float(accuracy),
    "num_samples": int(total_samples)
}

with open("final_loss_20.json", "w") as f:
    json.dump(results, f)

with open("inversion_parts_sonar_20.txt", "r", encoding="utf-8") as f:
    text = f.readline().strip()

results_final = {
    "date": now,
    "test_loss": float(avg_loss),
    "test_accuracy": float(accuracy),
    "num_samples": int(total_samples),
    "best_val_acc_model": val_acc,
    "prompt": text
}

if os.path.exists(FINAL_JSON_PATH):
    try:
        with open(FINAL_JSON_PATH, "r") as f:
            existing_data = json.load(f)
    except json.JSONDecodeError:
        existing_data = []
else:
    existing_data = []

# Agregar nuevo resultado
existing_data.append(results_final)

# Guardar todo como JSON válido
with open(FINAL_JSON_PATH, "w") as f:
    json.dump(existing_data, f, indent=2)

print("✅ JSON actualizado correctamente")

#with open(FINAL_JSON_PATH, "a") as f:
 #   f.write(json.dumps(results_final) + "\n")
    
write_global_best(Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/global_best_20.txt"), 0.0)


