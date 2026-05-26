import os
import argparse
import time
from pathlib import Path
import json
import torch
import torch.nn as nn
import torch.optim as optim
#import torch.distributed as dist
#from torch.nn.parallel import DistributedDataParallel as DDP
#from torch.utils.data import Dataset, DataLoader, DistributedSampler
from collections import Counter
import subprocess
import json
import torch
import random
import yaml
import numpy as np
import joblib
import wandb

def write_seed_prompt(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{value}\n")

def read_final_loss():
    with open("final_loss.json") as f:
        return json.load(f)["test_accuracy"]

def load_sweep_config(path):
    with open(path, "r") as f:
        sweep_config = yaml.safe_load(f)
    return sweep_config

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--embed_dim", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--a_1", type=float, default=0.2)
    parser.add_argument("--a_2", type=float, default=0.2)
    parser.add_argument("--a_3", type=float, default=0.2)
    
    
    #BASE_EMB_PATH = "embedding_x0.pt"

    #base_data = torch.load(BASE_EMB_PATH)
    #base_embedding = base_data["embeddings"].to("cuda")
    """
    EMB_DIR = Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/prompts_emb")

    embedding_files = sorted(EMB_DIR.glob("embeddings_p*.pt"))

    if len(embedding_files) == 0:
        raise ValueError("No se encontraron embeddings base")

    selected_file = random.choice(embedding_files)

    seed_number = int(selected_file.stem.split("_p")[-1])

    write_seed_prompt(
        Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/seed_prompt.txt"),
        seed_number
    )
    
    print(f"🎯 Usando embedding base: {selected_file.name}")

    base_data = torch.load(selected_file)
    base_embedding = base_data["embeddings"].to("cuda")
    
    
    """
    
    EMB_SWEEP_DIM = 334

    for i in range(1, EMB_SWEEP_DIM + 1):
        parser.add_argument(f"--x_{i}", type=float, default=0.0)
    
    args = parser.parse_args()

    e1 = torch.load("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/embeddings_e1.pt")["embeddings"].to("cuda")
    e2 = torch.load("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/embeddings_e2.pt")["embeddings"].to("cuda")
    e3 = torch.load("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/embeddings_e3.pt")["embeddings"].to("cuda")
    
    pca_85 = joblib.load("pca_85_variance.joblib")
    
    """e1_red = pca_85.transform(e1)
    e2_red = pca_85.transform(e2)
    e3_red = pca_85.transform(e3)"""
    
    e1_red = pca_85.transform(
    e1.cpu().numpy().reshape(1, -1)
    )

    e2_red = pca_85.transform(
        e2.cpu().numpy().reshape(1, -1)
    )

    e3_red = pca_85.transform(
        e3.cpu().numpy().reshape(1, -1)
    )
    
    e1_red = torch.tensor(
    e1_red.squeeze(),
    dtype=torch.float32,
    device="cuda"
    )

    e2_red = torch.tensor(
        e2_red.squeeze(),
        dtype=torch.float32,
        device="cuda"
    )

    e3_red = torch.tensor(
        e3_red.squeeze(),
        dtype=torch.float32,
        device="cuda"
    )
    
    sweep_vector = []

    for i in range(1, EMB_SWEEP_DIM + 1):
        sweep_vector.append(getattr(args, f"x_{i}"))

    a = torch.tensor([args.a_1, args.a_2, args.a_3], dtype=torch.float32, device="cuda")

    a = torch.softmax(a, dim=0)

    a1, a2, a3 = a
    
    base_embedding = a1*e1_red + a2*e2_red + a3*e3_red
    
    print("###########")
    print(a)
    print(a1)
    print(a2)
    print(a3)
    print("###########")
    sweep_vector = torch.tensor(sweep_vector, dtype=torch.float32, device="cuda")
    
    stats = torch.load("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/embedding_stats_std_var.pt")

    k = 2
    
    #var_per_dim = stats["variance"]
    std_per_dim = stats["std"].to(base_embedding.device)
    
    #std_per_dim_red = pca_85.transform(std_per_dim)
    
    std_per_dim_red = pca_85.transform(
    std_per_dim.cpu().numpy().reshape(1, -1)
    )

    std_per_dim_red = torch.tensor(
        std_per_dim_red.squeeze(),
        dtype=torch.float32,
        device="cuda"
    )
    
    #embeddings = sweep_vector
    
    perturbation = k * (std_per_dim_red * sweep_vector)
    
    embeddings = base_embedding + perturbation
    
    print(sweep_vector)
    
    print(perturbation)
    
    SAVE_PATH = "embeddings_sonar_spsa.pt"
    
    print(embeddings)
    
    #new_embeddings = pca_85.inverse_transform(embeddings)
    
    new_embeddings = pca_85.inverse_transform(
    embeddings.detach().cpu().numpy().reshape(1, -1)
    )

    new_embeddings = torch.tensor(
        new_embeddings.squeeze(),
        dtype=torch.float32
    )
    
    torch.save(
        {"embeddings": new_embeddings.cpu()},
        SAVE_PATH
    )

    # ============================================================
    #   W&B INIT
    # ============================================================
    wandb.init(project="LLM_opti", config=vars(args))
    print(f"[Rank 0] Iniciando run con config: {wandb.config}")
    
#    wandb.init(mode="disabled")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    sweep_config = load_sweep_config("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/sweep.yml")

    #EMB_DIM = 768
        
    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage0_decoder_decoder.py"], check=True)

    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage1_generate_llm.py"], check=True)

    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage2_embeddings.py"], check=True)
    
    #subprocess.run(["python", "stage2_embeddings.py"], check=True)

    #subprocess.run([
    #   "wandb", "agent",
    #  "--count", "20",
    # "josue-moreno-espol/MLP_llm_optimization_6000/SWEEP_ID"
    #], check=True)
    
    sweep_id = wandb.sweep(
        sweep_config,
        project="LLM_model_optimization_500_sonar",
        entity="josue-moreno-espol"
    )

    print(f"Sweep creado: {sweep_id}")
    
    subprocess.run(
        [
            "wandb", "agent",
            "--count", "60",
            f"josue-moreno-espol/LLM_model_optimization_500_sonar/{sweep_id}"
        ],
        check=True
    )
    
    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage3_testing.py"], check=True)

        # ------------------ LOGGING ------------------
        
    val_acc = read_final_loss()
    
    wandb.log({
        "val_acc": val_acc,
    }, commit=True)
    print(f"val_acc={val_acc:.4f}")


if __name__ == "__main__":
    main()

