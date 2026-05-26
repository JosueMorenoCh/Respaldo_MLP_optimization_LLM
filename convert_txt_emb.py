import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# =============================
# CONFIGURACIÓN
# =============================
TXT_FOLDER = Path("/data/VLM/Test_VLMs_FruVer/images/queries/assistant/Qwen3_Descrip_gen/description") 
LABEL_MAP_PATH = Path("/data/VLM/Test_VLMs_FruVer/label_map.json") 
OUTPUT_PATH = Path("Data_response_emb.json")


MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
model = SentenceTransformer(MODEL_NAME)


# =============================
# CARGAR MAPEO
# =============================
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)

txt_files = sorted(
    TXT_FOLDER.glob("*.txt"),
    key=lambda p: int(p.stem.split("_")[1])  # orden por query_number
)

# =============================
with open(OUTPUT_PATH, "w") as out_file:
    for txt_file in txt_files:
        
        # ---------------------------------------
        # 1. Leer texto
        # ---------------------------------------
        text = txt_file.read_text(encoding="utf-8", errors="ignore")

        # ---------------------------------------
        # 2. Extraer SKU del nombre
        # Formato esperado: query_number_SKU.txt
        # Ejemplo: query_00123_310404000.txt
        # ---------------------------------------
        stem = txt_file.stem               # "query_00123_310404000"
        parts = stem.split("_")

        if len(parts) < 3:
            print(f"Nombre inesperado, saltando: {txt_file.name}")
            continue

        sku = parts[-1]   # última parte es el SKU

        if sku not in label_map:
            print(f"SKU {sku} no está en label_map. Saltando...")
            continue

        class_id = label_map[sku]   # entero

        # ---------------------------------------
        # 3. Generar embedding
        # ---------------------------------------
        emb = model.encode(text, convert_to_numpy=True)
        emb_list = emb.tolist()  # JSON requiere listas, no numpy arrays

        # ---------------------------------------
        # 4. Construir entrada JSON
        # ---------------------------------------
        entry = {
            "response": text,
            "class": class_id,
            "embedding": emb_list
        }

        # ---------------------------------------
        # 5. Guardar línea JSON
        # ---------------------------------------
        out_file.write(json.dumps(entry) + "\n")

print(f"\n✔ Dataset generado correctamente en: {OUTPUT_PATH}")