import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# =============================
# CONFIGURACIÓN
# =============================
TXT_FOLDER = Path("/data/VLM/Test_VLMs_FruVer/Models_test_VLM/descriptions_6000") 
#LABEL_MAP_PATH = Path("/data/VLM/Test_VLMs_FruVer/Models_test_VLM/label_map.json") 
OUTPUT_PATH = Path("Data_response_emb_llm_testing_5.json")


MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
model = SentenceTransformer(MODEL_NAME)

def extract_id(path):
    return int(path.stem.split("_")[1])

files = sorted(TXT_FOLDER.glob("*.txt"), key=extract_id)

#print(files)

def parse_filename(path: Path):
    # query_1_25.txt → ["query", "1", "25"]
    parts = path.stem.split("_")
    sample_id = int(parts[1])
    class_id = int(parts[2])
    return sample_id, class_id

# =============================
# CARGAR MAPEO
# =============================

with open(OUTPUT_PATH, "w") as out_file:
    
    for file in tqdm(files):
        
        sample_id, class_id = parse_filename(file)
        
        text = file.read_text(encoding="utf-8", errors="ignore").replace("\n", " ").strip()
        
        emb = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        
        entry = {
            "response": text,
            "class": class_id,
            "embedding": emb.tolist()
        }
        
        out_file.write(json.dumps(entry) + "\n")



print(f"\n✔ Dataset generado correctamente en: {OUTPUT_PATH}")


