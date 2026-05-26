import os
import json
import shutil
import random  #  para mezclar

# Carpetas
source_dir = "images/dev_set"           # carpeta original
output_dir = "images/queries/user2"     # carpeta nueva con nombres normalizados

os.makedirs(output_dir, exist_ok=True)

dataset = []

# Listar imágenes y mezclar
all_images = [f for f in os.listdir(source_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
random.shuffle(all_images)  #  mezcla aleatoriamente

# Recorremos las imágenes ya mezcladas
for idx, filename in enumerate(all_images):
    # Etiqueta (antes del primer "_")
    label = filename.split("_")[0].lower()
    
    # Nombre nuevo
    sample_name = f"test_sample{idx+1}"
    new_filename = f"{sample_name}.jpg"
    
    # Rutas completas
    src_path = os.path.join(source_dir, filename)
    dst_path = os.path.join(output_dir, new_filename)
    
    # Copiar y renombrar
    shutil.copy(src_path, dst_path)
    
    # Guardar datos
    dataset.append({
        "filename": new_filename,
        "label": label
    })

# Guardar el JSON final al mismo nivel del script
output_json = "dataset.json"
with open(output_json, "w") as f:
    json.dump(dataset, f, indent=4)

print(f"✅ {len(dataset)} imágenes copiadas a '{output_dir}' y JSON generado en '{output_json}'")
