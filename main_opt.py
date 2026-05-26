import torch
from pathlib import Path
import subprocess
import wandb
import yaml

def load_sweep_config(path):
    with open(path, "r") as f:
        sweep_config = yaml.safe_load(f)
    return sweep_config

def write_seed_prompt(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{value}\n")

sweep_config = load_sweep_config("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/sweep.yml")

# =========================
# CONFIG
# =========================
embeddings_dir = Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/prompts_emb")
working_embedding_path = Path("embeddings_sonar_spsa.pt")

stage0 = "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage0_decoder_decoder.py"
stage1 = "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage1_generate_llm.py"
stage2 = "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage2_embeddings.py"
stage3 = "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/stage3_testing.py"

# =========================
# LOOP PRINCIPAL
# =========================
embedding_files = sorted(embeddings_dir.glob("*.pt"))

print(f"Total embeddings: {len(embedding_files)}")

for i, emb_file in enumerate(embedding_files, start=1):
    print(f"\n🚀 Procesando: {emb_file.name}")

    write_seed_prompt(Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/seed_prompt.txt"), i)
    
    # =========================
    # 1. CARGAR EMBEDDING
    # =========================
    data = torch.load(emb_file)

    if "embeddings" not in data:
        print(f"⚠️ Archivo inválido: {emb_file}")
        continue

    embeddings = data["embeddings"]

    # =========================
    # 2. GUARDAR COMO INPUT GLOBAL
    # =========================
    torch.save(
        {"embeddings": embeddings.cpu()},
        working_embedding_path
    )

    print("✅ Embedding listo")

    # =========================
    # 3. PIPELINE
    # =========================
    try:
        subprocess.run(["python", stage0], check=True)
        subprocess.run(["python", stage1], check=True)
        subprocess.run(["python", stage2], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error en stages: {e}")
        continue

    # =========================
    # 4. SWEEP W&B
    # =========================
    try:
        sweep_id = wandb.sweep(
            sweep_config,
            project="LLM_model_optimization_500_sonar",
            entity="josue-moreno-espol"
        )

        print(f"🎯 Sweep creado: {sweep_id}")

        subprocess.run(
            [
                "wandb", "agent",
                "--count", "80",
                f"josue-moreno-espol/LLM_model_optimization_500_sonar/{sweep_id}"
            ],
            check=True
        )

    except Exception as e:
        print(f"❌ Error en sweep: {e}")
        continue

    # =========================
    # 5. TEST FINAL
    # =========================
    try:
        subprocess.run(["python", stage3], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error en testing: {e}")
        continue

    print(f"✅ COMPLETADO: {emb_file.name}")
    

sweep_config_2 = load_sweep_config("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/sweep_train_llm.yml")

sweep_id_2 = wandb.sweep(
    sweep_config_2,
    project="LLM_model_optimization_sonar_SPSA",
    entity="josue-moreno-espol"
)

print(f"🎯 Sweep creado: {sweep_id_2}")

subprocess.run(
    [
        "wandb", "agent",
        "--count", "100",
        f"josue-moreno-espol/LLM_model_optimization_sonar_SPSA/{sweep_id_2}"
    ],
    check=True
)
