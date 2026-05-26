
import wandb

from scipy.optimize import minimize
import subprocess
import json
import torch
import random
import yaml
import numpy as np
import optuna

MAX_CYCLES = 250

def read_final_loss():
    with open("final_loss.json") as f:
        return json.load(f)["test_loss"]

def load_sweep_config(path):
    with open(path, "r") as f:
        sweep_config = yaml.safe_load(f)
    return sweep_config

sweep_config = load_sweep_config("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/sweep.yml")

EMB_DIM = 768
SAVE_PATH = "embeddings_sonar.pt"

def objective(trial):
    
    z_z = []
    
    for i in range(len(x0)):
        
        z_i = trial.suggest_float(f"x{i}",-2.0,2.0)
        z_z.append(z_i)
    
    z_numpy = np.array(z_z)
    
    print("noram:",np.linalg.norm(z_numpy - x0))
    
    print(z_numpy)
    
    z = torch.tensor(z_numpy, dtype=torch.float32, device="cuda")
    
    print(z)
    
    embeddings = z
    
    torch.save({
        "embeddings": embeddings.cpu()
    }, SAVE_PATH)
    
    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/stage0_decoder.py"], check=True)

    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/stage1_generate_llm.py"], check=True)

    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/stage2_embeddings.py"], check=True)
    
    #subprocess.run(["python", "stage2_embeddings.py"], check=True)

    #subprocess.run([
     #   "wandb", "agent",
      #  "--count", "20",
       # "josue-moreno-espol/MLP_llm_optimization_6000/SWEEP_ID"
    #], check=True)
    
    sweep_id = wandb.sweep(
        sweep_config,
        project="LLM_model_optimization_500",
        entity="josue-moreno-espol"
    )

    print(f"Sweep creado: {sweep_id}")
    
    subprocess.run(
        [
            "wandb", "agent",
            "--count", "70",
            f"josue-moreno-espol/LLM_model_optimization_500/{sweep_id}"
        ],
        check=True
    )
    
    
    subprocess.run(["python", "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/stage3_testing.py"], check=True)
    
    return read_final_loss()

data = torch.load("embeddings.pt")

x0 = data["embeddings"].reshape(-1).cpu().numpy()


print("Vector inicial de optimizacion")
print(data)
print(x0)
print("########################")


study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler()
)

study.optimize(objective,n_trials= MAX_CYCLES)

print("Best loss:", study.best_value)
print("Best params:", study.best_params)

"""
res = minimize(
    objective,
    x0,
    method="L-BFGS-B",
    jac="2-point",
    options={
        "maxiter": 20,
        "disp": True,
        "workers":40
    }
)

res = minimize(
    objective,
    x0,
    method="Powell",
    options={
        "maxiter": 50,
        "disp": True,
        "workers":40
    }
)









z_z = []
    
    for i in range(len(x0)):
        
        z_i = trial.suggest_float(f"x{i}",-2.0,2.0)
        z_z.append(z_i)
    
    z_numpy = np.array(z_z)
    
    print("noram:",np.linalg.norm(z_numpy - x0))
    
"""
