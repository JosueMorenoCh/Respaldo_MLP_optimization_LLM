from pathlib import Path

from PIL import Image

import random
import json

from tqdm import tqdm

from sentence_transformers import SentenceTransformer

import os

from collections import defaultdict

from datetime import datetime


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


def extract_id(path, number):

    if number == 1:

        return int(path.stem.split("_")[2])

    else:

        return int(path.stem.split("_")[1])


def extract_class_id(path):

    return int(path.stem.split("_")[3])


def parse_filename(path: Path):

    # query_1_25.txt → ["query", "1", "25"]

    parts = path.stem.split("_")

    sample_id = int(parts[1])

    class_id = int(parts[2])

    return sample_id, class_id


# Función auxiliar para guardar

def guardar_jsonl(lista_datos, ruta):

    with open(ruta, 'w') as f:

        for item in lista_datos:

            f.write(json.dumps(item) + "\n")


projectPath = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/test_samples_6000"
)

resultPath = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_6600"
)

OUTPUT_PATH = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/Data_response_emb_llm.json"
)

directOuput = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization"
)

directOutput_2 = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/agrupated_data_tte"
)


files = sorted(
    resultPath.glob("*.txt"),
    key=lambda p: extract_id(p, 5)
)


MODEL_NAME_emb = "sentence-transformers/all-mpnet-base-v2"

model = SentenceTransformer(MODEL_NAME_emb)


with open(OUTPUT_PATH, "w") as out_file:

    for file in tqdm(files):

        sample_id, class_id = parse_filename(file)

        text = file.read_text(
            encoding="utf-8",
            errors="ignore"
        ).replace("\n", " ").strip()

        emb = model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        entry = {
            "response": text,
            "class": class_id,
            "embedding": emb.tolist()
        }

        out_file.write(json.dumps(entry) + "\n")


SEED = 42

datos = []

por_clase = defaultdict(list)


# 1. Cargar todo el archivo en memoria

with open(OUTPUT_PATH, 'r') as f:

    for linea in f:

        if linea.strip():

            # Ignorar líneas vacías

            #print(linea)

            datos.append(json.loads(linea))


print(f"Total de datos encontrados: {len(datos)}")


# 2. Barajar (Shuffle) con semilla fija

random.seed(SEED)

for item in datos:

    por_clase[item["class"]].append(item)


datos_train = []

datos_val = []

datos_test = []


n = 0.8


for clase, items in por_clase.items():

    random.shuffle(items)

    n_total = len(items)

    n_val_2 = int(n_total * n)

    n_training = int(n_total * n)

    n_val_1 = int(n_training * n)

    n_train = int(n_training * n)

    train = items[:n_val_1+1]

    val = items[n_val_1+1:n_val_2+1]

    test = items[n_val_2+1:]

    datos_train.extend(train)

    datos_val.extend(val)

    datos_test.extend(test)


# Mezclar cada conjunto final

random.shuffle(datos_train)

random.shuffle(datos_val)

random.shuffle(datos_test)


"""
# 3. Calcular el corte

indice_corte = int(len(datos) * 0.7)

datos_testing = datos[indice_corte:]

datos_training = datos[:indice_corte]

indice_corte_tra = int(len(datos_training)*0.7)

datos_train = datos[:indice_corte_tra]

datos_val = datos[indice_corte_tra:]
"""


# 4. Guardar los dos archivos nuevos

ruta_train = os.path.join(
    directOuput,
    "train.json"
)

ruta_val = os.path.join(
    directOuput,
    "val.json"
)

ruta_testing = os.path.join(
    directOuput,
    "test.json"
)

ruta_train_1 = os.path.join(
    directOutput_2,
    f"{timestamp}_train.json"
)

ruta_val_1 = os.path.join(
    directOutput_2,
    f"{timestamp}_val.json"
)

ruta_testing_1 = os.path.join(
    directOutput_2,
    f"{timestamp}test.json"
)


guardar_jsonl(datos_train, ruta_train)

guardar_jsonl(datos_val, ruta_val)

guardar_jsonl(datos_test, ruta_testing)

#guardar_jsonl(datos_train, ruta_train_1)

#guardar_jsonl(datos_val, ruta_val_1)

#guardar_jsonl(datos_test, ruta_testing_1)


print("-" * 30)

print("✅ ¡Listo! Archivos generados:")

print(f"📁 TRAIN (70%): {ruta_train} ({len(datos_train)} datos)")

print(f"📁 VAL (30%): {ruta_val} ({len(datos_val)} datos)")

print("-" * 30)