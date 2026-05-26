import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json
import torch.nn.functional as F
import re
from datetime import datetime
import time

from transformers import AutoTokenizer, AutoProcessor, Qwen3VLForConditionalGeneration
from PIL import Image
from pathlib import Path

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

projectPath = Path("/data/VLM/Test_VLMs_FruVer")
csv_path = projectPath / "inference_times.csv"

if csv_path.exists():
    df_times = pd.read_csv(csv_path)
else:
    df_times = pd.DataFrame(columns=["query", "inference_ms", "prediction", "timestamp"])

# Carpeta de queries
query_dir = projectPath / "images" / "queries" / "user2"
queries = sorted(
    query_dir.glob("*.jpg"),
    key=lambda x: int(x.stem.replace("test_sample", ""))
)

# ------------------------------
# 1. Cargar modelo, processor y tokenizer
# ------------------------------
MODEL_PATH = "Qwen/Qwen3-VL-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
DEVICE = "cuda:0"

# Indica explícitamente que todo el modelo vaya a GPU 0
device_map = {"": 0}  # "" significa que todas las capas van a esa GPU

model = Qwen3VLForConditionalGeneration.from_pretrained(
MODEL_PATH, 
dtype=torch.bfloat16,       
device_map="auto",         # reparte en varias GPUs / CPU
)

inference_times = []

# 🕵️‍♂️ Detective de Capas
print("Buscando la capa de embeddings...")
if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
    print("✅ RUTA CONFIRMADA: model.model.embed_tokens")
    print(model.model.embed_tokens)
else:
    print("❌ Ruta diferente. Imprimiendo modelo para buscar manualmente:")
    print(model)
#model.to(DEVICE)

#processor = AutoProcessor.from_pretrained(MODEL_PATH)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
#print("Longitud máxima de tokens:", model.language_model.config.max_position_embeddings)

# ------------------------------
# 4. Construir conversación con ejemplos
# ------------------------------

classes = [  "green apple", "pear", "carrot", "pineapple",
  "papaya", "lime", "red onion", "avocado",
  "tomato", "red pepper", "white onion", "ginger",
  "banana", "green plantain", "papa chola (Andean potato)",
  "garlic", "green pepper", "cucumber", "granadilla", "yellow pepper",
  "tomatillo", "naranjilla", "celery", "orange", "aloe vera", "red dragon fruit",
  "kiwi", "red apple", "passion fruit", "peach", "watermelon"]


classes = ["green-apple","pear", "carrot", "pineapple", "papaya", "lime", "red-apple"
               "red-onion", "avocado", "tomato", "red-pepper", "white-onion", "ginger",
               "green-pepper", "yellow-red-apple","yellow-pepper", "garlic", "granadilla",
               "cucumber", "hass-avocado", "red-skinned-potato", "banana", "green-plantain"]

classes = ["apple","pear", "carrot", "pineapple", "papaya", "lime",
               "onion", "avocado", "tomato", "pepper", "ginger",
                "garlic","banana","plantain", "potato",
               "granadilla", "cucumber"]

classes = ["ginger","carrot","arracacha","cucumber","grapefruit","pear","papaya",
            "garlic","orange","pineapple", "avocado","broccoli","cauliflower","chamomile",
            "banana","celery","chard","parsley","little-orange","aloe-vera","mango","granadilla","tamarillo","red-dragon-fruit","brown-coconut",
            "red-plum","red-apple","green-apple","green-pepper","yellow-pepper",
            "red-pepper","tomato","red-onion","white-onion","squash-pumpkin","empty","lime",
            "mandarin-orange","red-potato","green-plantain","spinach","turnip"]


labels_str_1 = "[" + ", ".join(classes) + "]"

labels_labels_1= [
    {
        "label": "papaya",
        "english_name": "Papaya",
        "spanish_name": "Papaya",
        "description": "PAPAYA HAWAYANA POR UNIDAD"
    },
    {
        "label": "green-apple",
        "english_name": "Green Apple",
        "spanish_name": "Manzana verde",
        "description": "MANZANA VERDE IMPORTADA PREMIUM POR KILO"
    },
    {
        "label": "pear",
        "english_name": "Pear",
        "spanish_name": "Pera",
        "description": "PERA IMPORTADA PACKHAMS POR UNIDAD"
    },
    {
        "label": "banana",
        "english_name": "Banana",
        "spanish_name": "Guineo",
        "description": "GUINEO POR KILO"
    },
    {
        "label": "green-plantain",
        "english_name": "Green plantain",
        "spanish_name": "Platano verde",
        "description": "PLATANO VERDE POR KILO"
    },
    {
        "label": "red-skinned-potato",
        "english_name": "Red-skinned potato",
        "spanish_name": "Papa chola",
        "description": "PAPA CHOLA POR KILO"
    },
    {
        "label": "lime",
        "english_name": "Key lime",
        "spanish_name": "Limon sutil",
        "description": "LIMON SUTIL POR KILO"
    },
    {
        "label": "tomato",
        "english_name": "Tomato",
        "spanish_name": "Tomate",
        "description": "TOMATE RINON INVERNADERO POR KILO"
    },
    {
        "label": "red-onion",
        "english_name": "Red onion",
        "spanish_name": "Cebolla colorada",
        "description": "CEBOLLA COLORADA POR KILO"
    },
    {
        "label": "avocado",
        "english_name": "Avocado",
        "spanish_name": "Aguacate",
        "description": "AGUACATE POR KILO"
    },
    {
        "label": "white-onion",
        "english_name": "White onion",
        "spanish_name": "Cebolla perla",
        "description": "CEBOLLA PERLA POR KILO"
    },
    {
        "label": "garlic",
        "english_name": "Garlic",
        "spanish_name": "Ajo",
        "description": "AJO C/CASCARA POR KILO"
    },
    {
        "label": "green-pepper",
        "english_name": "Green pepper",
        "spanish_name": "Pimiento verde",
        "description": "PIMIENTO VERDE POR KILO"
    },
    {
        "label": "carrot",
        "english_name": "Carrot",
        "spanish_name": "Zanahoria",
        "description": "ZANAHORIA POR KILO"
    },
    {
        "label": "red-pepper",
        "english_name": "Red pepper",
        "spanish_name": "Pimiento rojo",
        "description": "PIMIENTO ROJO POR KILO"
    },
    {
        "label": "hass-avocado",
        "english_name": "hass avocado",
        "spanish_name": "Aguacate hass",
        "description": "AGUACATE HASS POR KILO"
    },
    {
        "label": "cucumber",
        "english_name": "Cucumber",
        "spanish_name": "Pepino",
        "description": "PEPINO POR KILO"
    },
    {
        "label": "red-apple",
        "english_name": "Red apple",
        "spanish_name": "Manzana roja",
        "description": "MANZANA ROJA IMPORTADA PREMIUM POR KILO"
    },
    {
        "label": "ginger",
        "english_name": "Ginger",
        "spanish_name": "Jeginbre",
        "description": "JENGIBRE POR KILO"
    },
    {
        "label": "granadilla",
        "english_name": "Granadilla",
        "spanish_name": "Granadilla",
        "description": "GRANADILLA POR KILO"
    },
    {
        "label": "pineapple",
        "english_name": "Pineapple",
        "spanish_name": "Pina golden",
        "description": "PINA GOLDEN POR UNIDAD"
    },
    {
        "label": "yellow-pepper",
        "english_name": "Yellow pepper",
        "spanish_name": "Pimiento amarillo",
        "description": "PIMIENTO AMARILLO POR KILO"
    },
    {
        "label": "royal-gala-apple",
        "english_name": "Royal gala apple",
        "spanish_name": "Manzana royal gala",
        "description": "MANZANA ROYAL GALA IMPORTADA POR KILO"
    }
]

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

N_H = 5

labels_labels_1 = [
    {
        "label": "papaya",
        "english_name": "Papaya",
        "spanish_name": "Papaya",
        "description": "A large elongated fruit with smooth green-to-orange skin depending on ripeness; oval shape with tapered ends; surface uniformly smooth without scales or ridges."
    },
    {
        "label": "green-apple",
        "english_name": "Green apple",
        "spanish_name": "Manzana verde",
        "description": "A round fruit with smooth, glossy light-green to bright-green skin; uniform color; firmer matte appearance than red apples; no red streaks or yellow base tones."
    },
    {
        "label": "pear",
        "english_name": "Pear",
        "spanish_name": "Pera",
        "description": "A fruit with a distinctive bulbous bottom and narrower top near the stem; smooth green or yellow-green skin; matte surface with small speckles."
    },
    {
        "label": "banana",
        "english_name": "Banana",
        "spanish_name": "Guineo",
        "description": "A long, curved fruit with a smooth yellow or yellow-green peel; uniform surface without ridges; slender stem; softer curvature and thinner body than a plantain."
    },
    {
        "label": "green-plantain",
        "english_name": "Green plantain",
        "spanish_name": "Plátano verde",
        "description": "A large, thick, mostly straight fruit with a firm, thick green peel; more angular and rigid than a banana; bulkier ends and heavier overall appearance."
    },
    {
        "label": "red-skinned-potato",
        "english_name": "Red-skinned potato",
        "spanish_name": "Papa chola",
        "description": "A small round or oval tuber with a smooth or slightly rough red or pink peel; matte surface with shallow eyes; no stem or lobes."
    },
    {
        "label": "lime",
        "english_name": "Key lime",
        "spanish_name": "Limón sutil",
        "description": "A small round or oval green citrus fruit; slightly rough, porous skin; bright green color; smaller and rounder than typical lemons."
    },
    {
        "label": "tomato",
        "english_name": "Tomato",
        "spanish_name": "Tomate",
        "description": "A round or slightly flattened fruit with smooth, glossy red skin; may show a small star-shaped scar at the stem; no surface ridges or roughness."
    },
    {
        "label": "red-onion",
        "english_name": "Red onion",
        "spanish_name": "Cebolla colorada",
        "description": "A round or oval bulb with thin, shiny dry skin in red or purple tones; visible layered film; flat root base with dried fibers."
    },
    {
        "label": "avocado",
        "english_name": "Avocado",
        "spanish_name": "Aguacate",
        "description": "A smooth or lightly textured green-skinned fruit, oval or pear-shaped; brighter green and less rough than Hass; surface more uniform and less bumpy."
    },
    {
        "label": "white-onion",
        "english_name": "White onion",
        "spanish_name": "Cebolla perla",
        "description": "A round bulb with very light, almost white dry skin; smooth and glossy surface; no purple or yellow tones; dried root fibers at the base."
    },
    {
        "label": "garlic",
        "english_name": "Garlic",
        "spanish_name": "Ajo",
        "description": "A small bulb made of multiple attached cloves; white or pale skin that looks papery; irregular, segmented shape unlike a single-round bulb."
    },
    {
        "label": "green-pepper",
        "english_name": "Green pepper",
        "spanish_name": "Pimiento verde",
        "description": "A glossy, bright green pepper with smooth skin; typically four lobes; short thick green stem; boxy or slightly elongated shape."
    },
    {
        "label": "carrot",
        "english_name": "Carrot",
        "spanish_name": "Zanahoria",
        "description": "A long, tapered root with bright orange color; slightly rough surface with subtle vertical lines; thick top end and pointed tip."
    },
    {
        "label": "red-pepper",
        "english_name": "Red pepper",
        "spanish_name": "Pimiento rojo",
        "description": "A bright red glossy pepper with smooth skin; same shape as green pepper but fully red; four distinct lobes and green stem."
    },
    {
        "label": "hass-avocado",
        "english_name": "Hass avocado",
        "spanish_name": "Aguacate Hass",
        "description": "A dark green to almost black fruit with very rough, bumpy, thick skin; oval or pear-shaped; distinctly more textured than regular avocado."
    },
    {
        "label": "cucumber",
        "english_name": "Cucumber",
        "spanish_name": "Pepino",
        "description": "A long, straight, cylindrical fruit with smooth or lightly dotted dark green skin; uniform thickness; glossy surface; no large bumps."
    },
    {
        "label": "red-apple",
        "english_name": "Red apple",
        "spanish_name": "Manzana roja",
        "description": "A round fruit with smooth, shiny red skin; uniform color; firm surface; thin stem; lacks the striped pattern of Gala apples."
    },
    {
        "label": "ginger",
        "english_name": "Ginger",
        "spanish_name": "Jengibre",
        "description": "An irregular, knobby rhizome with light brown skin; rough and segmented surface; branched shape with multiple protrusions."
    },
    {
        "label": "granadilla",
        "english_name": "Granadilla",
        "spanish_name": "Granadilla",
        "description": "An oval fruit with hard, smooth orange skin often with tiny white speckles; uniform surface; no ridges; shape slightly elongated."
    },
    {
        "label": "pineapple",
        "english_name": "Pineapple",
        "spanish_name": "Piña golden",
        "description": "A large cylindrical fruit with a segmented diamond-patterned rind; yellow-brown scales; topped with a crown of long pointed green leaves."
    },
    {
        "label": "yellow-pepper",
        "english_name": "Yellow pepper",
        "spanish_name": "Pimiento amarillo",
        "description": "A bright yellow glossy pepper with smooth skin; four defined lobes; similar shape to green and red peppers but fully yellow."
    },
    {
        "label": "royal-gala-apple",
        "english_name": "Royal gala apple",
        "spanish_name": "Manzana royal gala",
        "description": "A round apple with shiny skin showing red stripes or streaks over a yellow-cream base; clear bicolor pattern; thin stem."
    }
]

labels_labels_1 = [
  {
    "label": "papaya",
    "description": "A large, elongated fruit, typically with tapered ends; the skin is smooth and changes uniformly from green to orange/yellow depending on ripeness; the surface has no roughness, segments, or ridges."
  },
  {
    "label": "green-apple",
    "description": "A spherical fruit with smooth, shiny skin; coloration is uniform in light to bright green tones (it does not feature stripes, speckles, or red undertones)."
  },
  {
    "label": "pear",
    "description": "A fruit with a distinctive piriform shape (a bulbous base and a clearly narrower top section near the stem); skin is smooth or slightly rough, generally green or yellowish-green, often covered with small brown speckles (lenticels)."
  },
  {
    "label": "banana",
    "description": "A long, curved, and slender fruit with a gentle, constant curvature; thin peel changes from green to yellow; cylindrical body without marked edges or ridges."
  },
  {
    "label": "green-plantain",
    "description": "A long and thick fruit, with a straighter and more angular shape; it has a thick, dark green peel, and the skin often features very marked **longitudinal edges or ridges** (a quadrangular appearance)."
  },
  {
    "label": "red-skinned-potato",
    "description": "A tuber with a round or oval shape; the skin is smooth or minimally rough and has a uniform red or pink color; it presents superficial \"eyes\"; it lacks stem or leaf structures."
  },
  {
    "label": "lime",
    "description": "A small, spherical citrus fruit; the bright green skin is slightly porous or rough (fine pebble texture); it has a thin peel."
  },
  {
    "label": "tomato",
    "description": "A fruit with a spherical or oval shape, featuring smooth and very glossy skin, with a uniform red color; it may show a star-shaped scar at the stem insertion point; it has no external divisions or lobulations."
  },
  {
    "label": "red-onion",
    "description": "A spherical or oval bulb covered with a thin, dry outer layer of deep red or purple color; internal layered structure is visible; flat base with dried roots."
  },
  {
    "label": "avocado",
    "description": "An oval or piriform fruit, covered with **smooth or minimally textured** skin; uniform bright green coloration (light to medium); the surface is significantly smooth and not bumpy."
  },
  {
    "label": "white-onion",
    "description": "A spherical or oval bulb with thin, dry outer skin that is pure white or nearly transparent; smooth surface without purple or yellow tones."
  },
  {
    "label": "garlic",
    "description": "A small bulb composed of multiple connected segments or **cloves**; outer skin is white or very pale and papery; segmented and irregular shape."
  },
  {
    "label": "green-pepper",
    "description": "A pepper with a square or slightly lobed shape; smooth and very glossy skin; uniform **green** color; typically features four defined lobes and a short stem."
  },
  {
    "label": "carrot",
    "description": "A long, tapered root with a bright orange color; the surface is semi-rough with subtle horizontal or vertical lines; a thicker top end that gradually narrows to a tip."
  },
  {
    "label": "red-pepper",
    "description": "A pepper with a square or slightly lobed shape; smooth and very glossy skin; uniform **red** color; typically features four defined lobes and a short stem."
  },
  {
    "label": "hass-avocado",
    "description": "An oval or piriform fruit, covered with a **very thick, rough, and extremely bumpy** skin (coarse pebble appearance); dark green coloration that can be nearly black when ripe."
  },
  {
    "label": "cucumber",
    "description": "A long, straight, and cylindrical fruit; skin is smooth or slightly spiny, with a uniform dark green color; ends are typically truncated; no bulges."
  },
  {
    "label": "red-apple",
    "description": "A spherical fruit with smooth, shiny skin; **uniform** and solid red coloration, without stripes, streaks, or contrasts with a base color (not bicolor)."
  },
  {
    "label": "ginger",
    "description": "An irregularly shaped, knobby, and branched rhizome; the skin is light brown and rough, segmented into distinct sections with multiple protrusions."
  },
  {
    "label": "granadilla",
    "description": "An oval fruit, typically with hard, smooth skin; uniform orange color, often with small visible white spots or dots."
  },
  {
    "label": "pineapple",
    "description": "A large, cylindrical fruit, covered by a segmented rind with a diamond pattern or yellow-brown scales; topped with a crown of long, pointed green leaves."
  },
  {
    "label": "yellow-pepper",
    "description": "A pepper with a square or slightly lobed shape; smooth and very glossy skin; uniform **yellow** color; typically features four defined lobes and a short stem."
  },
  {
    "label": "yellow-red-apple",
    "description": "A spherical fruit with smooth, shiny skin; features a **bicolor** pattern of red stripes or streaks over a cream-yellow base; the color pattern is not uniform."
  }
]

# Convert to pretty JSON
metadata_json = json.dumps(labels_labels_1, indent=4, ensure_ascii=False)

#print(metadata_json)



def decodificar_vector(vector, model, tokenizer):
    """
    Toma un vector (o lote de vectores) y encuentra la palabra más cercana en el vocabulario.
    """
    # 1. Obtenemos la matriz de embeddings original (El Diccionario)
    # [151936, 4096]
    embedding_matrix = model.model.language_model.embed_tokens.weight
    
    # 2. Calculamos la similitud (Producto Punto)
    # Esto compara tu vector contra TODAS las palabras del diccionario
    # vector: [1, 4096] @ matrix.T: [4096, 151936] -> logits: [1, 151936]
    logits = torch.matmul(vector, embedding_matrix.T)
    
    # 3. Buscamos el ganador
    token_id = torch.argmax(logits, dim=-1)
    
    # 4. Decodificamos a texto
    texto = tokenizer.decode(token_id)
    return texto, token_id.item()

# --- CÓMO USARLO DENTRO DE TU HOOK ---

def modificar_embeddings_hook(module, inputs, output):
    input_ids = inputs[0]
    
    if output.shape[1] > 1:
        special_ids_list = tokenizer.all_special_ids
        
        # Convertimos a Tensor y movemos a la GPU para que la comparación sea rápida
        special_ids_tensor = torch.tensor(special_ids_list, device=input_ids.device)
        
        mask_atacable = ~torch.isin(input_ids, special_ids_tensor)
        
        # ... (Tu código de máscara y ruido aquí) ...
        embeddings = output.clone()
        # ... (aplicar ruido) ...
        print(embeddings)
        print(embeddings.size())
        noise = torch.randn_like(output)
        noise = noise / (noise.norm(dim=-1, keepdim=True))
        
        epsilon = 0.5
        
        embeddings[mask_atacable] += epsilon * noise[mask_atacable]
        
        print(embeddings[mask_atacable].size())
        # === INSPECCIÓN EN TIEMPO REAL ===
        # Vamos a ver qué pasó con el token "fruit" (índice 1320 en tu ejemplo anterior)
        idx_interes = 820
        
        vector_original = output[0, idx_interes] # Antes del ruido
        vector_ruidoso = embeddings[0, idx_interes] # Después del ruido
        
        txt_orig, _ = decodificar_vector(vector_original, model, tokenizer)
        txt_ruido, _ = decodificar_vector(vector_ruidoso, model, tokenizer)
        
        print(f"\n🔍 INSPECCIÓN DE DAÑO (Token {idx_interes}):")
        print(f"   Original: '{txt_orig}'")
        print(f"   Ruidoso:  '{txt_ruido}'")
        
        return embeddings
    else:
        return output

historial_inputs_ids=[]

labels_list = []

# Cargar etiquetas reales
with open("dataset.json", "r") as f:
    real_data = json.load(f)
y_true = [item["label"].strip().lower() for item in real_data]

n_tokens = 0

special_token_start = '<|vision_start|>'
special_token_end = '<|vision_end|>'

for idx, query_path in enumerate(queries):
    query_img = Image.open(query_path).convert("RGB")#.resize((336, 336))
    query_text = f"""
    You are an expert in visual classification of fruits and vegetables, which are placed on a retail weighting scale.

Your task is to analyze the <image> and generate {N_H} independent classification hypotheses of what fruit or vegetable it depicts, from the <Valid Classes>.

<Valid Classes>:
{labels_str_1}

### 4. Conclusion
- **Output Format (STRICT):** Your response MUST ONLY be a structured list in the following format, including only the <prediction label> and <summary> for each hypothesis, obtain during the previous tasks. Do not add any conversational text or extra explanation.
Use the following output format :
Hypothesis i: <prediction label> | <summary> 
    """
    
    #conversation_for_query = copy.deepcopy(conversation)

    #conversation_for_query = copy.deepcopy(conversation)

    # Añadir turno de evaluación
    conversation = [{
        "role": "user",
        "content": [
            {"type": "image", "image": query_img},
            {"type": "text", "text": query_text}
        ]
    }]
      
    inputs = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
    )
     
    # ==========================================
    # 🕵️‍♂️ INSPECTOR DE TOKENS (DEBUGGER)
    # ==========================================
    print("\n" + "="*50)
    print("🔍 ANALIZANDO ESTRUCTURA DE INPUT_IDS")
    print("="*50)

    # Tomamos la primera secuencia del batch (usualmente batch=1)
    # Asegúrate de que inputs["input_ids"] esté en CPU para iterar rápido
    ids_to_print = inputs["input_ids"][0].cpu().numpy()
    special_ids_set = set(tokenizer.all_special_ids)

    print(f"{'IDX':<6} | {'ID':<8} | {'TIPO':<10} | {'TOKEN DECODIFICADO'}")
    print("-" * 60)

    for i, tid in enumerate(ids_to_print):
        # Decodificar el token individualmente manteniendo los especiales visibles
        token_str = tokenizer.decode([tid], skip_special_tokens=False)
        
        # Determinar si es especial o texto
        if tid in special_ids_set:
            tipo = "🛑 SPECIAL" 
            # Limpiamos el string para que se vea bien (repr muestra \n y espacios)
            content = repr(token_str) 
        else:
            tipo = "📝 TEXTO"
            content = repr(token_str)

        # IMPRIMIR
        # (Opcional: Si quieres ver SOLO donde cambia de texto a imagen, descomenta los ifs)
        print(f"{i:<6} | {tid:<8} | {tipo:<10} | {content}")

    print("="*50 + "\n")
    
    torch.cuda.synchronize()
    start = time.time()
    
    print(set(tokenizer.all_special_ids))
    
    emb_layer = model.model.language_model.embed_tokens 

    handle = emb_layer.register_forward_hook(modificar_embeddings_hook)
    
    
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,         
            do_sample=False,           # greedy search = menos memoria
            use_cache=True,  # activa caching eficiente
            
        )
    handle.remove()
    torch.cuda.synchronize()
    end = time.time()
    
    infer_time = end - start
    inference_times.append(infer_time)
    print(f"Query {idx+1}: {infer_time:.4f} s")
    
    input_ids = inputs["input_ids"]#.to(DEVICE)
    historial_inputs_ids.append(input_ids)
    
    output_ids = outputs[0]
    #print(inputs)
    # Extraer solo los tokens generados nuevos
    new_tokens = output_ids[input_ids.shape[1]:]
    response = processor.decode(new_tokens, skip_special_tokens=True)
    #response = processor.decode(outputs[0], skip_special_tokens=True)

    # Limpiar respuesta
    response = response.replace("\n", " ").strip()
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()

    save_dir = projectPath / "images" / "queries" / "assistant" / "Qwen3_Descrip_gen" /"description"
    save_dir.mkdir(parents=True, exist_ok=True)

    # query_img_path es el Path de la imagen — si no lo tienes usa tu variable de imagen cargada
    query_name = Path(query_path).stem  # ejemplo: "test_sample1_313000"

    match = re.search(r"_(\d+)$", query_name)
    if match:
        big_id = match.group(1) 
    else:
        big_id = "unknown"

    output_file = save_dir / f"query_{idx+1}_{big_id}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(response)

    print("Descripción guardada en:", output_file)

    # Extrae todo lo que está entre ": " y " |"
    labels = re.findall(r'Hypothesis\s*\d+:\s*([^|]+)\s*\|', response)
    labels = [label.strip().lower() for label in labels]
    labels = [label.strip().lower().replace(" ", "-") for label in labels]


    labels_list.append(labels)
    print(labels)
    #print(labels_list)

    #tops = {f"top{i+1}": [p[i] for p in labels_list if len(p) > i] for i in range(N_H)}

    #print(tops)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(query_img)
    ax.axis("off")

    # Agregar texto debajo usando plt.figtext
    plt.figtext(0.5, 0.01, response, wrap=True, ha="center", fontsize=10)

    # Carpeta de resultados
    save_dir = projectPath / "images" / "queries" / "assistant" / "Qwen3_Descrip_gen" /"image_description_2" 
    os.makedirs(save_dir, exist_ok=True)

    # Guardar en archivo
    save_path = os.path.join(save_dir, f"query_{idx+1}_{big_id}.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Guardada la query {idx+1} en {save_path}")

    df_times.loc[len(df_times)] = {
        "query": query_path.name,
        "inference_ms": infer_time,
        "prediction": response,
        "timestamp": datetime.now().isoformat()
    }

    # Guardar el CSV actualizado
    df_times.to_csv(csv_path, index=False)

    print(f"{query_path.name}: {infer_time} ms")
    
    # Quitar el turno de evaluación para el siguiente query
    conversation.pop()



print("\n--- INFERENCE TIME SUMMARY ---")
print(f"Total samples: {len(inference_times)}")
print(f"Average inference: {sum(inference_times)/len(inference_times):.4f} s")
print(f"Min: {min(inference_times):.4f} s")
print(f"Max: {max(inference_times):.4f} s")

"""

tops = {f"top{i+1}": [p[i] for p in labels_list if len(p) > i] for i in range(N_H)}

for name, y_pred in tops.items():
    print(f"\n{'='*10} {name.upper()} {'='*10}")

    # 1️⃣ Accuracy general
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy general: {acc:.4f}")

    # 2️⃣ Precision, Recall y F1 por clase
    precision = precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

    for idx, cls in enumerate(classes):
        print(f"{cls}: Precision={precision[idx]:.3f}, Recall={recall[idx]:.3f}, F1={f1[idx]:.3f}")

    # 3️⃣ Promedios globales (macro y weighted)
    precision_macro = precision_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)

    print(f"\nPromedio Macro: Precision={precision_macro:.3f}, Recall={recall_macro:.3f}, F1={f1_macro:.3f}")


# ------------------------------
# 🔍 Evaluación Top-K
# ------------------------------

# Construir diccionario dinámico hasta N_H
top_k_results = {k: [] for k in range(1, N_H + 1)}

for i, preds in enumerate(labels_list):
    true_label = y_true[i]
    for k in range(1, N_H + 1):
        correct = true_label in preds[:k]
        top_k_results[k].append(correct)

# Calcular accuracy Top-K
top_k_accs = {}
for k in range(1, N_H + 1):
    acc = sum(top_k_results[k]) / len(top_k_results[k])
    top_k_accs[k] = round(float(acc), 4)
    print(f"Top-{k} Accuracy: {acc:.4f}")

# ------------------------------
# 🖼️ Mostrar errores por nivel Top-K
# ------------------------------

error_dir = projectPath / "images" / "queries" / "assistant" / f"{MODEL_PATH.split('/')[-1]}_Errors"
os.makedirs(error_dir, exist_ok=True)

for k in range(1, N_H + 1):
    print(f"\n🔴 Ejemplos incorrectos en Top-{k}:")
    for i, preds in enumerate(labels_list):
        true_label = y_true[i]
        if true_label not in preds[:k]:
            print(f"  Imagen {i+1} → GT={true_label}, Pred={preds[:k]}")

            query_img = Image.open(queries[i]).convert("RGB")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(query_img)
            ax.axis("off")
            title = f"GT: {true_label}\nPredicciones Top-{k}: {preds[:k]}"
            plt.figtext(0.5, 0.02, title, wrap=True, ha="center", fontsize=9)

            save_path = os.path.join(error_dir, f"error_top{k}_img{i+1}.png")
            plt.savefig(save_path, bbox_inches="tight")
            plt.close(fig)

# ------------------------------
# 💾 GUARDAR RESULTADOS EN JSON
# ------------------------------

results_data = {
    "model_name": MODEL_PATH,
    "prompt_version": "Qwen3_M3",  # puedes cambiarlo
    "num_hypotheses": N_H,
    "classes": classes,
    "y_true": y_true,
    "predictions": labels_list,
    "metrics": {
        **{f"top{k}_accuracy": acc for k, acc in top_k_accs.items()}
    },
    "per_class": {}
}
results_data["system_prompt"] = conversation[0]["content"][0]["text"]

# Métricas detalladas por clase para cada top-k
for name, y_pred in tops.items():
    precision = precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

    for idx, cls in enumerate(classes):
        if cls not in results_data["per_class"]:
            results_data["per_class"][cls] = {}
        results_data["per_class"][cls][name] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1": round(float(f1[idx]), 4),
        }

"310411000, "

# Guardar resultados en JSON
json_save_path = projectPath / "results" / "metrics"
os.makedirs(json_save_path, exist_ok=True)


file_name = f"results_{MODEL_PATH.split('/')[-1]}_{N_H}H_M3_new_{timestamp}.json"
full_path = os.path.join(json_save_path, file_name)

with open(full_path, "w", encoding="utf-8") as f:
    json.dump(results_data, f, indent=4, ensure_ascii=False)

print(f"\n✅ Resultados guardados en: {full_path}")

"""