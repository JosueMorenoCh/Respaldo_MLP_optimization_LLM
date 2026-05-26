import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json

from transformers import AutoTokenizer, AutoProcessor, LlavaNextProcessor, LlavaNextForConditionalGeneration
from PIL import Image
from pathlib import Path

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

projectPath = Path("/data/VLM/Test_VLMs_FruVer")

# Carpeta de anchor
anchor_dir = projectPath / "images" / "examples_images"
anchors = [Image.open(p).convert("RGB") for p in sorted(anchor_dir.glob("*.jpg"))]

for p in sorted(anchor_dir.glob("*.png")):
    print(p.name)
"""
# Carpeta de outliers
outlier_dir = projectPath / "images" / "outliers"
outliers = [Image.open(p).convert("RGB") for p in outlier_dir.glob("*.jpg")]
"""

# Carpeta de queries
query_dir = projectPath / "images" / "queries" / "user2"
queries = sorted(
    query_dir.glob("*.jpg"),
    key=lambda x: int(x.stem.replace("test_sample", ""))
)

# ------------------------------
# 1. Cargar modelo, processor y tokenizer
# ------------------------------
#MODEL_PATH = "llava-hf/llava-1.5-7b-hf"
#MODEL_PATH = "llava-hf/llava-v1.6-mistral-7b-hf"
MODEL_PATH = "llava-hf/llava-v1.6-mistral-7b-hf"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
DEVICE = "cuda:0"

IMAGE_TOKEN_ID = tokenizer.convert_tokens_to_ids("<image>")

print(IMAGE_TOKEN_ID)

# Indica explícitamente que todo el modelo vaya a GPU 0
device_map = {"": 0}  # "" significa que todas las capas van a esa GPU

model = LlavaNextForConditionalGeneration.from_pretrained(
MODEL_PATH, 
torch_dtype=torch.float16,       
device_map="auto",         # reparte en varias GPUs / CPU
)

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
processor = LlavaNextProcessor.from_pretrained(MODEL_PATH)
print("Longitud máxima de tokens:", model.language_model.config.max_position_embeddings)


# Carpetas de salida
#save_dir_anchors = projectPath / "images" / "anchors"
#save_dir_outliers = projectPath / "images" / "outliers"
#os.makedirs(save_dir_anchors, exist_ok=True)
#os.makedirs(save_dir_outliers, exist_ok=True)

# ------------------------------
# 4. Construir conversación con ejemplos
# ------------------------------
conversation = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": 
                    f"""
                    # Fruit and Vegetable Classifier — System
You are an assistant specialized in classifying images of fruits and vegetables captured on retail weighing scales.

- All images are captured on a retail weighting scale in grocery/produce store environments.
- Ignore background, scale display, stickers, or irrelevant elements. Focus only on the visible fruit/vegetable even if slightly blurred or cropped.
- Carefully analyze shape, silhouette, surface texture, color tones, stem/leaf features, reflectivity, and skin/layering patterns.
- Do not rely solely on color. Prioritize structural and texture cues when shape is ambiguous.
- Select the top label first, then remove it from the candidate list before choosing the second, and then remove the second before choosing the third.
Think step by step and anwser
                    """
            }
        ]
    }
]

"""
                # Fruit and Vegetable Classifier
## System Instructions

You are an assistant specialized in classifying images of fruits and vegetables.

- All images are captured on a retail weighing scale, typically in a grocery or fruit/vegetable store environment.
- Ignore the background, scale display, stickers, or other distractions. Focus in the fruit or vegetable, which may sometimes be slightly out of focus.
- Analyze the **shape, silhouette, and color tones** carefully. If multiple units appear, consider the dominant visual cues to identify the type.
- Always aim to produce a **single, concise label** corresponding to the fruit or vegetable.

### Additional Suggestions for Accuracy:
- Consider **surface texture** (smooth, rough, leafy, layered) and **distinctive parts** (stems, leaves, segments) when available.
- Take into account **lighting, shadows, and transparency effects**.
- Focus on the **dominant object** if multiple items of the same type are present.


Return just a single label


# Fruit and Vegetable Classifier
## System Instructions

You are an assistant specialized in classifying images of fruits and vegetables placed inside translucent plastic bags.

- All images are captured on a retail weighing scale, typically in a grocery or fruit/vegetable store environment.
- Each bag contains only **one type of fruit or vegetable**, although it may contain multiple units (e.g., 1, 3, or 4 items). Focus only on the type, not the number of items.
- Ignore the background, scale display, stickers, or other distractions. Focus entirely on the bag and its contents, which may sometimes be slightly out of focus.
- Analyze the **shape, silhouette, and color tones** carefully. If multiple units appear, consider the dominant visual cues to identify the type.
- If the object is **unclear or ambiguous**, respond with: `"cannot determine"`.
- Always aim to produce a **single, concise label** corresponding to the fruit or vegetable.

### Additional Suggestions for Accuracy:
- Consider **surface texture** (smooth, rough, leafy, layered) and **distinctive parts** (stems, leaves, segments) when available.
- Take into account **lighting, shadows, and transparency effects** caused by the bag.
- Focus on the **dominant object** if multiple items of the same type are present.


#Product detection

##system instructions

You are a visual recognition model designed for retail-scale image classification.
The images come from electronic weighing scales commonly used in supermarkets or local grocery stores.
The products are in translucent or semi-transparent bags.
However, your task is **only** to identify the main product inside the bag or on the scale.


### System rules:

1. Carefully analyze the image and internally reason step-by-step (do not output your reasoning).
2. Focus only on the visible product in the bag — ignore all background, scale displays, stickers, and bags.
3. If the product is not exactly one of the listed categories, just say Not in the List.

The list of product

[apple, orange, onion]

"""

labels_lists_1 = ["Granny smith apple","Pear", "Carrot", "Pineapple", "Papaya",
               "Tomato", "Onion", "Lime", "grapefruit",
               "arracacha", "avocado", "Gala apple"]
labels_lists_2 = ["Malus domestica", "Pyrus communis", "Daucus carota", "Ananas comosus", "Carica papaya",
               "Solanum lycopersicum", "Allium cepa", "Citrus aurantifolia", "Citrus paradisi",
               "Arracacia xanthorrhiza", "Persea americana"]
labels_lists_3 = ["green-apple","Pear", "Carrot", "Pineapple", "Papaya",
               "Tomato", "Onion", "Lime", "grapefruit",
               "arracacha", "avocado", "red-apple"]
labels_str_1 = "[" + ", ".join(labels_lists_3) + "]"

"""
You are an expert in social media linguistic analysis, specialized in short-form text from Twitter.
"""


labels_list = []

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

def modificar_embeddings_hook(module, inputs, output):
    input_ids = inputs[0]
    
    B, T = input_ids.shape
    custom_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    
    
    if output.shape[1] > 1:
        
        for b in range(B):
            image_positions = (input_ids[b] == IMAGE_TOKEN_ID).nonzero(as_tuple=True)[0]

            if len(image_positions) > 0:
                last_image_idx = image_positions[-1].item()
                
                start = last_image_idx + 3
                end = T - 4
                
                if start < end:             
                    custom_mask[b, start:end] = True
            else:
                if T > 3:
                    custom_mask[b, :-3] = True
        """        
        print("\n🧠 MÁSCARA POST-IMAGEN")
        print(f"{'IDX':<6} | {'TOKEN':<20} | MASK")
        print("-" * 45)
        
        ids_cpu = input_ids[0].cpu().tolist()
        mask_cpu = custom_mask[0].cpu().tolist()
        
        for i, (tid, m) in enumerate(zip(ids_cpu, mask_cpu)):
            tok = tokenizer.decode([tid], skip_special_tokens=False)
            print(f"{i:<6} | {repr(tok):<20} | {m}")
        """
        special_ids_list = tokenizer.all_special_ids
        
        # Convertimos a Tensor y movemos a la GPU para que la comparación sea rápida
        special_ids_tensor = torch.tensor(special_ids_list, device=input_ids.device)
        
        mask_atacable = ~torch.isin(input_ids, special_ids_tensor)
        
        # ... (Tu código de máscara y ruido aquí) ...
        embeddings = output.clone()
        # ... (aplicar ruido) ...
        #print(embeddings)
        #print(embeddings.size())
        noise = torch.randn_like(output)
        noise = noise / (noise.norm(dim=-1, keepdim=True))
        
        epsilon = 0.5
        #2935
        #embeddings[custom_mask] += epsilon * noise[custom_mask]
        
        print(embeddings[custom_mask].size())
        # === INSPECCIÓN EN TIEMPO REAL ===
        # Vamos a ver qué pasó con el token "fruit" (índice 1320 en tu ejemplo anterior)
        
        idx_interes = 2935
        
        compressed_embedding = torch.load("compressed_prompt.pt")

        #print(compressed_embedding.size())
        
        #print(compressed_embedding)
        
        embeddings[0, idx_interes, :] = compressed_embedding
        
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




for idx, query_path in enumerate(queries):
    query_img = Image.open(query_path).convert("RGB")#.resize((336, 336))
    query_text = "Describe la imagen tal y como hemso estado hablando en las instrucciones"

    #conversation_for_query = copy.deepcopy(conversation)

    # Añadir turno de evaluación
    conversation.append({
        "role": "user",
        "content": [
            {"type": "image", "image": query_img},
            {"type": "text", "text": query_text}
        ]
    })
      
    # Todas las imágenes en la conversación (anchors + outliers + query)
    # all_images = all_example_images + [query_img]

    inputs = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
    )
    #print(inputs)
    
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
    
    #inputs = processor(images=query_img, text=query_text, return_tensors="pt")

    # Asegurar que todo va a GPU
    #inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    
    #     # DEBUG: cuántos tokens de texto estás enviando
    # try:
    #     n_tokens = inputs["input_ids"].shape[1]
    #     print(f"[DEBUG] Tokens en input: {n_tokens}")
    # except Exception:
    #     print("[DEBUG] No pude obtener input_ids shape; omitiendo token count")
    print(set(tokenizer.all_special_ids))
    
    emb_layer = model.model.language_model.embed_tokens 

    handle = emb_layer.register_forward_hook(modificar_embeddings_hook)
    
    with torch.no_grad():
        outputs = model(
            **inputs,
            max_new_tokens=150,         
            output_hidden_states=True,
            return_dict=True
            #do_sample=True,           # greedy search = menos memoria
            #use_cache=True,      # activa caching eficiente
            #temperature=0.01
        )
    handle.remove()
    #print("Output tokens:", generate_ids.shape[-1])
    # Generar respuesta de forma determinista (beam search para estabilidad)
    # generate_ids = model.generate(
    #     **inputs,
    #     max_new_tokens=140,
    #     do_sample=False,
    #     num_beams=3,
    #     early_stopping=True
    # )
    input_ids = inputs["input_ids"]#.to(DEVICE)
    output_ids = outputs[0]
    hidden_states = outputs.hidden_states
    last_hidden = hidden_states[-1]
    #print(last_hidden.shape)
    x = 194
    vector_x = last_hidden[0, x]      # shape: [4096]
    #print(vector_x.shape)
    print(vector_x)
    #print(last_hidden[0,195])
    #print(last_hidden[0,193])
    # Extraer solo los tokens generados nuevos
    new_tokens = output_ids[input_ids.shape[1]:]
    response = processor.decode(new_tokens, skip_special_tokens=True)
    #response = processor.decode(outputs[0], skip_special_tokens=True)
    """
    # Limpiar respuesta
    response = response.replace("\n", " ").strip()
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()
    print("-------------")
    print(response)
    print("-------------")
    #crear lista de predcit label
    predit_label = response.split()[0].lower()
    labels_list.append(predit_label)
    # Mostrar imagen con texto y guardarla
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(query_img)
    ax.axis("off")

    # Agregar texto debajo usando plt.figtext
    plt.figtext(0.5, 0.01, response, wrap=True, ha="center", fontsize=10)

    # Carpeta de resultados
    save_dir = projectPath / "images" / "queries" / "assistant" / "LLaVa_M1" 
    os.makedirs(save_dir, exist_ok=True)

    # Guardar en archivo
    save_path = os.path.join(save_dir, f"query_{idx+1}.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Guardada la query {idx+1} en {save_path}")
    """
    # Quitar el turno de evaluación para el siguiente query
    conversation.pop()


"""

n_input_tokens = inputs["input_ids"].shape[-1]
n_output_tokens = outputs.shape[-1] - n_input_tokens

print("="*25,"MODEL","="*25)
print(model)
print("="*25,"PROCESSOR","="*25)
print(processor)
print("="*25,"INPUTS","="*25)
print(inputs)
print("="*25,"OUTPUTS","="*25)
print(outputs)
print("="*50)
print("Input tokens:", n_input_tokens)
print("New tokens generated:", n_output_tokens)
print("Total tokens (prompt + output):", outputs.shape[-1])
print(labels_list)


# Cargar etiquetas reales
with open("dataset.json", "r") as f:
    real_data = json.load(f)

# Suponiendo que tu lista de predicciones es labels_list
y_true = [item["label"].strip().lower() for item in real_data]
y_pred = [item.strip().lower() for item in labels_list]  # si tu pred JSON es solo lista de strings

# Definir clases posibles
classes = ["green-apple", "pear", "carrot", "pineapple", "papaya", "tomato", "onion", "lemon", "red-apple", "grapefruit", "arracacha", "avocado"]


# 5️⃣ Identificar imágenes con errores de clasificación
errores = []
for item, true_label, pred_label in zip(real_data, y_true, y_pred):
    if true_label != pred_label:
        errores.append({
            "filename": item["filename"],
            "true_label": true_label,
            "pred_label": pred_label
        })

# Mostrar resumen
print(f"\nTotal de errores: {len(errores)} de {len(y_true)} imágenes")

# Guardar en un JSON para revisar
with open("misclassified_samples/misclassified_samples_m1.json", "w") as f:
    json.dump(errores, f, indent=4)


######  metricas #####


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

# 4️⃣ Matriz de confusión
cm = confusion_matrix(y_true, y_pred, labels=classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Matriz de Confusión")
plt.savefig("confusion_matrix/confusion_matrix_m1.png", bbox_inches="tight")
plt.close()


"""