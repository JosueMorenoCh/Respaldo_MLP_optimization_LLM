"""

#generar dataset completo de un .txt
from pathlib import Path

# =============================
# CONFIGURACIÓN
# =============================

TEXT_PATH = Path("/data/VLM/Test_VLMs_FruVer/train_text.txt")
LABEL_PATH = Path("/data/VLM/Test_VLMs_FruVer/train_labels.txt")
OUTPUT_DIR = Path("/data/VLM/Test_VLMs_FruVer/Models_test_VLM/test_Test")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================
# CARGAR ARCHIVOS
# =============================

with open(TEXT_PATH, "r", encoding="utf-8") as f:
    texts = [line.strip() for line in f if line.strip()]

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f if line.strip()]

# =============================
# VALIDACIÓN
# =============================

assert len(texts) == len(labels), \
    f"ERROR: textos={len(texts)} labels={len(labels)} no coinciden"

print(f"✔ Total muestras: {len(texts)}")

# =============================
# GENERAR ARCHIVOS
# =============================

for i, (text, label) in enumerate(zip(texts, labels), start=1):

    filename = f"test_sample_{i}_{label}.txt"
    filepath = OUTPUT_DIR / filename

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)

print(f"\n✔ {len(texts)} archivos generados en: {OUTPUT_DIR}")
"""


import os
import shutil
from collections import defaultdict

# =========================
# CONFIG
# =========================
SRC_DIR = "/data/VLM/Test_VLMs_FruVer/Models_test_VLM/test_Test"
DST_DIR = "/data/VLM/Test_VLMs_FruVer/Models_test_VLM/test_Test_12000"
SAMPLES_PER_CLASS = 4000
VALID_LABELS = {0, 1, 2}

os.makedirs(DST_DIR, exist_ok=True)

# =========================
# RECOLECTAR ARCHIVOS
# =========================
files_by_label = defaultdict(list)

for fname in os.listdir(SRC_DIR):
    if not fname.endswith(".txt"):
        continue

    parts = fname.replace(".txt", "").split("_")
    if len(parts) < 4:
        continue

    try:
        label = int(parts[-1])
    except:
        continue

    if label in VALID_LABELS:
        files_by_label[label].append(fname)

print(len(files_by_label[0]))
print(len(files_by_label[1]))
print(len(files_by_label[2]))
# =========================
# SELECCIÓN Y COPIA
# =========================

total_copied = 0

for label in sorted(VALID_LABELS):
    files = files_by_label[label]

    print(f"Label {label}: encontrados {len(files)} archivos")

    if len(files) < SAMPLES_PER_CLASS:
        print(f"⚠️  WARNING: Label {label} tiene solo {len(files)} samples")

    selected = files[:SAMPLES_PER_CLASS]

    for fname in selected:
        src = os.path.join(SRC_DIR, fname)
        dst = os.path.join(DST_DIR, fname)
        shutil.copy2(src, dst)

    total_copied += len(selected)
    print(f"Label {label}: copiados {len(selected)}")

print("\n======================================")
print(f"TOTAL COPIADOS: {total_copied}")
print("Distribución final balanceada")
