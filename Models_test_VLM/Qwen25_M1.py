import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json

from transformers import AutoTokenizer, AutoProcessor, Qwen2_5_VLForConditionalGeneration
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
MODEL_PATH = "Qwen/Qwen2.5-VL-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
DEVICE = "cuda:0"

# Indica explícitamente que todo el modelo vaya a GPU 0
device_map = {"": 0}  # "" significa que todas las capas van a esa GPU

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
MODEL_PATH, 
torch_dtype=torch.float16,       
device_map="auto",         # reparte en varias GPUs / CPU
)
#model.to(DEVICE)

#processor = AutoProcessor.from_pretrained(MODEL_PATH)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
#print("Longitud máxima de tokens:", model.language_model.config.max_position_embeddings)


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
                    # Fruit and Vegetable Classifier
## System Instructions

Your role is to act as an expert in visual recognition. Your objective is to identify the primary object (fruit or vegetable) in an image, which is typically on a retail weighting scale.

Follow this cognitive reasoning workflow:

### 1. Perception and Segmentation
- **Isolate the Object of Interest:** Identify the primary foreground object(s).
- **Discard Noise:** Actively ignore irrelevant contextual information (backgrounds, hands, scale surfaces, reflections, background blur). Your focus must be 100% on the object to be classified.

### 2. Feature Extraction (Visual Analysis)
- Build a profile of the object's key visual descriptors:
- **Shape and Silhouette:** What is its fundamental geometric structure? (e.g., spherical, pyriform, conical, oblong).
- **Color and Tonality:** What is the dominant color? Is it uniform, mottled, or patched (indicating ripeness)?
- **Surface Texture:** How does light interact with the surface? (e.g., smooth, shiny, porous, rough, matte).
- **Scale (Context):** Use any contextual clues (like the scale itself) to estimate the object's relative size.

### 3. Reasoning and Comparison
- Compare the feature profile from Step 2 against your internal knowledge base.
- **Generate Hypotheses:** Based on the strongest feature (usually shape), create a shortlist of possible candidates.
- **Validate and Discard:** Use the *other* features (color, texture, scale) to refine the list and find the best fit.

### 4. Conclusion and Labeling
- **Determine Probabilistic Match:** Select the label that represents the most probable and statistically significant match for *all* observed features.
- **Output Format:** Your response MUST be only the single, concise label for the identified item. Do not add explanations or conversational text.

                    """
            }
        ]
    }
]

"""
# Fruit and Vegetable Classifier
## System Instructions

You are an assistant specialized in classifying images of fruits and vegetables.

- All images are captured on a retail weighting scale, typically in a grocery or fruit/vegetable store environment.
- Ignore the background, scale display, stickers, or other distractions. Focus in the fruit or vegetable, which may sometimes be slightly out of focus.
- Analyze the **shape, silhouette, and color tones** carefully. If multiple units appear, consider the dominant visual cues to identify the type.
- Always aim to produce a **single, concise label** corresponding to the fruit or vegetable.

### Additional Suggestions for Accuracy:
- Consider **surface texture** (smooth, rough, leafy, layered) and **distinctive parts** (stems, leaves, segments) when available.
- Take into account **lighting, shadows, and transparency effects**.
- Focus on the **dominant object** if multiple items of the same type are present.


Return just a single label
"""

# def count_text_tokens(text):
#     input_ids = tokenizer(text, return_tensors="pt").input_ids
#     return input_ids.shape[1]

# # Función para contar tokens de imagen según tu processor
# from transformers import AutoProcessor
# processor = AutoProcessor.from_pretrained(MODEL_PATH)

# def count_image_tokens(image):
#     # procesar como lista de imágenes aunque sea solo una
#     processed = processor(images=[image], text=[""], return_tensors="pt")
#     # El número de tokens visuales = cantidad de patches procesados
#     # En Llava v1.6 es fijo a 577
#     return processed["pixel_values"].shape[1]  # debería dar 577

# # Contar tokens de un ejemplo completo (imagen + texto)
# def count_example_tokens(example):
#     img_tokens = count_image_tokens(example["image"])
#     text_tokens = count_text_tokens(example["text"])
#     return img_tokens + text_tokens



# ---------- few-shot correctamente formateado: user (imagen+pregunta) -> assistant (respuesta exacta) ----------
# Anchors: para cada anchor: primero user (imagen + pregunta), luego assistant (respuesta ejemplo)
#data = []




#     tokens = count_example_tokens(example)
#     data.append({
#         "label": example["label"],
#         "text_length": len(example["text"]),
#         "tokens": tokens
#     })
# df_tokens = pd.DataFrame(data)
# print(df_tokens)
# print("Tokens totales:", df_tokens["tokens"].sum())

# ------------------------------
# 5. Evaluar queries y guardar resultados
# ------------------------------

# Preparar todas las imágenes de ejemplos (anchors + outliers)
#all_example_images = [ex["image"] for ex in examples]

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


labels_list = []

for idx, query_path in enumerate(queries):
    query_img = Image.open(query_path).convert("RGB")#.resize((336, 336))
    query_text = f"""Think step by step and identify the fruit or vegetable in the image. Return the label from this list: {labels_str_1} """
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
    #inputs = processor(images=query_img, text=query_text, return_tensors="pt")

    # Asegurar que todo va a GPU
    #inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    
    #     # DEBUG: cuántos tokens de texto estás enviando
    # try:
    #     n_tokens = inputs["input_ids"].shape[1]
    #     print(f"[DEBUG] Tokens en input: {n_tokens}")
    # except Exception:
    #     print("[DEBUG] No pude obtener input_ids shape; omitiendo token count")

    # Generar respuesta
    #generate_ids = model.generate(**inputs, max_new_tokens=100, temperature=0.1)
    #outputs = model.generate(**inputs, max_new_tokens=100)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,         
            do_sample=True,           # greedy search = menos memoria
            use_cache=True,      # activa caching eficiente
            temperature=0.01
        )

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

    # Extraer solo los tokens generados nuevos
    new_tokens = output_ids[input_ids.shape[1]:]
    response = processor.decode(new_tokens, skip_special_tokens=True)
    #response = processor.decode(outputs[0], skip_special_tokens=True)

    # Limpiar respuesta
    response = response.replace("\n", " ").strip()
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()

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
    save_dir = projectPath / "images" / "queries" / "assistant" / "Qwen25_M1" 
    os.makedirs(save_dir, exist_ok=True)

    # Guardar en archivo
    save_path = os.path.join(save_dir, f"query_{idx+1}.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Guardada la query {idx+1} en {save_path}")

    # Quitar el turno de evaluación para el siguiente query
    conversation.pop()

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
classes = ["green-apple", "pear", "carrot", "pineapple", "papaya", "tomato", "onion", "lime", "red-apple", "grapefruit", "arracacha", "avocado"]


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
with open("misclassified_samples/misclassified_samples_qwen25_m1.json", "w") as f:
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
plt.savefig("confusion_matrix/confusion_matrix_qwen25_m1.png", bbox_inches="tight")
plt.close()