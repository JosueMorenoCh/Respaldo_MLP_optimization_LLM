import os
import argparse
import time
from pathlib import Path
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from collections import Counter

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import wandb


# ============================================================
#   DATASET: Ahora lee JSONL directo (.json) O binarios (.pt)
# ============================================================
class EmbeddingDataset(Dataset):
    def __init__(self, data_path):
        self.data = []
        
        # Opción A: Es un archivo .pt (el viejo formato)
        if data_path.endswith('.pt'):
            print(f"Cargando binario: {data_path}")
            data = torch.load(data_path, weights_only=False) # Fix para warning torch 2.6
            self.emb = data["emb"]
            self.label = data["label"]
            
        # Opción B: Es tu archivo JSON / JSONL (TEXTO)
        else:
            print(f"Cargando JSON: {data_path}...")
            embeddings_list = []
            labels_list = []
            
            with open(data_path, 'r') as f:
                for line in f:
                    # Saltamos líneas vacías o corruptas
                    if not line.strip(): continue
                    try:
                        obj = json.loads(line)
                        embeddings_list.append(obj['embedding'])
                        #print(embeddings_list)
                        labels_list.append(obj['class'])
                        #print(labels_list)
                    except json.JSONDecodeError:
                        continue # Si una linea falla, la saltamos
            
            # Convertimos las listas a Tensores de PyTorch
            # Esto es lo que la GPU necesita masticar
            self.emb = torch.tensor(embeddings_list, dtype=torch.float32)
            self.label = torch.tensor(labels_list, dtype=torch.long)
            
            print(f"-> Cargados {len(self.label)} datos desde JSON.")

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return self.emb[idx], self.label[idx]


# ============================================================
#                 MODELO MLP
# ============================================================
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


# ============================================================
#                 ENTRENAMIENTO
# ============================================================

def read_global_best(path):
    if not path.exists():
        return 0.0
    try:
        content = path.read_text().strip()
        if content == "":
            return 0.0
        return float(content)
    except Exception:
        return 0.0


def write_global_best(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{value}\n")

def main():
    parser = argparse.ArgumentParser()

    # ----------- Paths -------------
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")

    # ----------- Hyperparams (sweeps) -------------
    parser.add_argument("--num_classes", type=int, default=28)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--width_decay_factor", type=float, default=0.7)

    # ----------- Otros -------------
    parser.add_argument("--embed_dim", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project_name", type=str, default="mlp_fruver")
    parser.add_argument("--early_stop", type=int, default=30, help="patience for early stopping")


    args = parser.parse_args()

    # ============================================================
    #   SETUP DDP
    # ============================================================
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl")

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    # ============================================================
    #   W&B INIT
    # ============================================================
    if rank == 0:
        wandb.init(project="MLP_FruVer", config=vars(args))
        print(f"[Rank 0] Iniciando run con config: {wandb.config}")
        
    else:
        wandb.init(mode="disabled")

    # ============================================================
    #   DATASET + SAMPLERS + LOADER
    # ============================================================
    train_dataset = EmbeddingDataset(args.train_path)
    val_dataset = EmbeddingDataset(args.val_path)

    
    
    num_classes = args.num_classes

    #print("TRAIN labels:", train_dataset.label.min().item(), train_dataset.label.max().item())
    #print("VAL   labels:", val_dataset.label.min().item(), val_dataset.label.max().item())
    #print("Num classes:", num_classes)

    #print("Distribución TRAIN:", Counter(train_dataset.label.tolist()))
    #print("Distribución VAL:", Counter(val_dataset.label.tolist()))
    
    #print(num_classes)
    
    #X = train_dataset.emb.numpy()
    #y = train_dataset.label.numpy()

    #for c in range(num_classes):
     #   idx = np.where(y == c)[0]
      #  sims = cosine_similarity(X[idx][:10], X[idx][:10])
       # print(f"Clase {c} sim media:", sims.mean())

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, sampler=val_sampler,
                            num_workers=2, pin_memory=True)

    # ============================================================
    #   MODELO
    # ============================================================
    model = MLP(
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        width=args.width,
        width_decay_factor=args.width_decay_factor,
        num_classes=num_classes,
        dropout=args.dropout
    ).to(device)

    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # ============================================================
    #   LOSS + OPTIMIZER
    # ============================================================
    criterion = nn.CrossEntropyLoss().to(device)
    print("Uso AdamW")
    optimizer = optim.AdamW(
            model.parameters(), 
            lr=args.lr, 
            weight_decay=args.weight_decay
        )    
    best_last_acc = read_global_best(Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/global_best_20.txt"))
    print(best_last_acc)
    best_val_acc = 0.0
    best_epoch = 0
    no_improve_epochs = 0
    patience = args.early_stop

    run_id = wandb.run.sweep_id
    
    # ============================================================
    #   LOOP PRINCIPAL
    # ============================================================
    for epoch in range(args.epochs):

        # ------------------ TRAIN ------------------
        model.train()
        train_sampler.set_epoch(epoch)

        total_loss, total_correct, total_samples = 0, 0, 0

        for emb, label in train_loader:
            emb, label = emb.to(device), label.to(device)

            optimizer.zero_grad()
            logits = model(emb)
            loss = criterion(logits, label)

            loss.backward()
            optimizer.step()

            preds = logits.argmax(1)
            total_loss += loss.item() * emb.size(0)
            total_correct += (preds == label).sum().item()
            total_samples += emb.size(0)

        # reduce across all GPUs
        t_loss = torch.tensor(total_loss, device=device)
        t_corr = torch.tensor(total_correct, device=device)
        t_samp = torch.tensor(total_samples, device=device)

        dist.all_reduce(t_loss)
        dist.all_reduce(t_corr)
        dist.all_reduce(t_samp)

        train_loss = t_loss.item() / t_samp.item()
        train_acc = t_corr.item() / t_samp.item()

        # ------------------ VAL ------------------
        model.eval()
        val_loss, val_correct, val_tot = 0, 0, 0

        with torch.no_grad():
            for emb, label in val_loader:
                emb, label = emb.to(device), label.to(device)

                logits = model(emb)
                #top5 = logits.topk(5, dim=1).indices
                loss = criterion(logits, label)

                preds = logits.argmax(1)
                val_loss += loss.item() * emb.size(0)
                val_correct += (preds == label).sum().item()
                val_tot += emb.size(0)

        # reduce
        v_loss = torch.tensor(val_loss, device=device)
        v_corr = torch.tensor(val_correct, device=device)
        v_tot = torch.tensor(val_tot, device=device)

        dist.all_reduce(v_loss)
        dist.all_reduce(v_corr)
        dist.all_reduce(v_tot)

        val_loss = v_loss.item() / v_tot.item()
        val_acc = v_corr.item() / v_tot.item()

        # ------------------ LOGGING ------------------
        if rank == 0:
            wandb.log({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "best_val_acc": best_val_acc,
                "epoch": epoch + 1
            }, commit=True)
            print(f"[Epoch {epoch+1}] train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        # ------------------ CHECKPOINT + EARLY STOPPING ------------------
        if rank == 0:
            improved = val_acc > best_val_acc

            if improved:
                best_val_acc = val_acc
                best_epoch = epoch
                no_improve_epochs = 0

                if best_val_acc > best_last_acc:
                
                    best_last_acc = best_val_acc
                    
                    write_global_best(Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/global_best_20.txt"), best_last_acc)
                    
                    #wandb.run.summary["best_val_acc"] = best_val_acc
                    #wandb.run.summary["best_epoch"] = best_epoch + 1
                    #wandb.run.summary["valid"] = True
                    
                    #wandb.run.summary["checkpoint"] = str(ckpt_path)
                    
                    
                    
                    ckpt_dir = Path(args.save_dir)
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    
                    ckpt = {
                        "epoch": epoch,
                        "best_last_acc": best_last_acc,
                        "val_acc": val_acc,

                        "model_config": {
                            "embed_dim": args.embed_dim,
                            "num_layers": args.num_layers,
                            "width": args.width,
                            "width_decay_factor": args.width_decay_factor,
                            "num_classes": args.num_classes,
                            "dropout": args.dropout,
                        },

                        "train_config": {
                            "lr": args.lr,
                            "weight_decay": args.weight_decay,
                            "batch_size": args.batch_size,
                            "epochs": args.epochs,
                            "seed": args.seed,
                        },

                        "data_config": {
                            "train_path": args.train_path,
                            "val_path": args.val_path,
                        },

                        "model_state_dict": model.module.state_dict(),
                    }

                    torch.save(ckpt, ckpt_dir / f"{run_id}_best_mlp_full_20.pth")
                    torch.save(ckpt, ckpt_dir / "best_mlp_full_20.pth")
                    
            else:
                no_improve_epochs += 1

        # Broadcast stopping signal
        should_stop = torch.tensor(
            1 if (rank == 0 and no_improve_epochs >= patience) else 0,
            device=device
        )
        dist.broadcast(should_stop, src=0)

        if should_stop.item() == 1:
            if rank == 0:
                print(f"\nEARLY STOPPING triggered at epoch {epoch+1}.")
                print(f"Mejor epoch: {best_epoch+1}   val_acc={best_val_acc:.4f}  best_val_total = {best_last_acc:.4f}\n")
            dist.barrier()
            break
        dist.barrier()
    if rank == 0:
        wandb.finish()
        print(f"Entrenamiento terminado. Mejor val_acc={best_val_acc:.4f}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

