import pandas as pd
import os
import json
from collections import Counter
csv_paths = [
    "Models_test_VLM/goemotions_1.csv",
    "Models_test_VLM/goemotions_2.csv",
    "Models_test_VLM/goemotions_3.csv",
]
output_dir = "Models_test_VLM/test_samples_all"

os.makedirs(output_dir, exist_ok=True)

# =============================
# Cargar CSV
# =============================

dfs = []
for p in csv_paths:
    print(f"Cargando: {p}")
    dfs.append(pd.read_csv(p))

df = pd.concat(dfs, ignore_index=True)

print(f"\nTotal filas combinadas: {len(df)}")


# =============================
# Definir labels
# =============================

labels = [
    "admiration","amusement","anger","annoyance","approval","caring","confusion",
    "curiosity","desire","disappointment","disapproval","disgust","embarrassment",
    "excitement","fear","gratitude","grief","joy","love","nervousness","optimism",
    "pride","realization","relief","remorse","sadness","surprise","neutral"
]

# Conteo por clase
counts = Counter()

for _, row in df.iterrows():
    for label in labels:
        if row[label] == 1:
            counts[label] += 1

# Mostrar resultados ordenados
print("\nDistribución total del dataset:\n")

total = 0
for label in labels:
    c = counts[label]
    total += c
    print(f"{label:15s}: {c}")

print("\nTotal muestras:", total)


# =============================
# Crear label_map.json
# =============================

label_map = {label: idx for idx, label in enumerate(labels)}

with open("Models_test_VLM/label_map.json", "w") as f:
    json.dump(label_map, f, indent=4, ensure_ascii=False)

print("label_map.json generado ✔")

# =============================
# Generar archivos .txt
# =============================

sample_id = 1
skipped = 0

for _, row in df.iterrows():

    text = str(row["text"]).strip()
    if not text or text == "nan":
        continue

    class_id = None

    for label in labels:
        if row[label] == 1:
            class_id = label_map[label]
            break

    # si no hay clase → saltar
    if class_id is None:
        skipped += 1
        continue

    filename = f"test_sample_{sample_id}_{class_id}.txt"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)

    sample_id += 1

print(f"{sample_id-1} archivos generados")
print(f"{skipped} ejemplos saltados por no tener etiqueta")
