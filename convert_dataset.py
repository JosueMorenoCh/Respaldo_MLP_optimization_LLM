import os
import json
import shutil
import random
from pathlib import Path

# Carpetas
source_root = "/data/VLM/Test_VLMs_FruVer/images/Dataset"
output_dir = "/data/VLM/Test_VLMs_FruVer/images/queries/user2"

# Limpiar carpeta destino
if os.path.exists(output_dir):
    for item in os.listdir(output_dir):
        item_path = os.path.join(output_dir, item)
        if os.path.isfile(item_path):
            os.remove(item_path)
        elif os.path.isdir(item_path):
            shutil.rmtree(item_path)
    print(f"🧹 Carpeta '{output_dir}' limpiada.")
else:
    os.makedirs(output_dir)
    print(f"📁 Carpeta '{output_dir}' creada.")

os.makedirs(output_dir, exist_ok=True)

dataset = []
all_images = []

valid_ext = (".jpg", ".jpeg", ".png")

# 1️⃣ Recorrer TODAS las subcarpetas y recolectar TODAS las imágenes
for subfolder in sorted(os.listdir(source_root)):
    folder_path = os.path.join(source_root, subfolder)

    if not os.path.isdir(folder_path):
        continue

    imgs = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_ext)]

    for img in imgs:
        all_images.append({
            "folder": subfolder.lower(),
            "filename": img,
            "path": os.path.join(folder_path, img)
        })

print(f"📸 Total imágenes encontradas: {len(all_images)}")

# 2️⃣ Mezclar TODAS las imágenes juntas
random.shuffle(all_images)

# 3️⃣ Copiar a output con nombres normalizados e incluyendo la carpeta
for idx, item in enumerate(all_images, start=1):
    new_name = f"test_sample{idx}_{item['folder']}.jpg"
    dst_path = os.path.join(output_dir, new_name)

    shutil.copy(item["path"], dst_path)

    dataset.append({
        "filename": new_name,
        "label": item["folder"]
    })

# 4️⃣ Guardar JSON
output_json = "dataset_shuffled.json"
with open(output_json, "w") as f:
    json.dump(dataset, f, indent=4)

print(f"\n✅ Proceso completado: {len(dataset)} imágenes copiadas.")
print(f"📄 JSON generado: {output_json}")
