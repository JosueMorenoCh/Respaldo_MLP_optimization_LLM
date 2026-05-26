import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json

from transformers import AutoTokenizer, AutoProcessor, Qwen3VLForConditionalGeneration
from PIL import Image
from pathlib import Path

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

projectPath = Path("/data/VLM/Test_VLMs_FruVer")

"""
# Cargar CSV
productos_df = pd.read_csv("/data/Embeddings/dataset_organized/jerarquia_producto.csv", sep=",")

# Función para obtener la descripción de un producto dado su código
def get_desc_producto(cod_producto, df):
    fila = df[df["cod_producto"] == cod_producto]
    if fila.empty:
        return None
    return fila.iloc[0]["desc_producto"]

class_ID = 247195000
descripcion = get_desc_producto(class_ID, productos_df)

# Products: [149731001: DETERGENTE EN POLVO MAS AHORRO 1 KG LIMON, 
#            242626001: JUGO PULP TETRABRIK 1 L DURAZNO, 
#            247195000: COLA COCA COLA 3.05 L ORIGINAL,           
#            257260000: ATUN LOMITOS EN ACEITE GIRASOL REAL 140 G A/F, 
#            257468000: ACEITE CRIOLLO 900 ML,
#            259771000: ARROZ MAS AHORRO 2 KG,
#            264111000: GALLETA DULCES CHIKI KRISPIZ 30 G CHOCOLATE, 
#            330723000: LECHE REYLECHE 900 ML ENTERA]


"""

#List for FruVer identification

#310410000,CEBOLLA COLORADA POR KILO
#314011000,MANZANA IMPORTADA GRANNY SMITH POR KILO
#310765000,ZANAHORIA BLANCA POR KILO
#310481000,NARANJA IMPORTADA PREMIUM POR KILO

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
MODEL_PATH = "Qwen/Qwen3-VL-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
DEVICE = "cuda:0"

# Indica explícitamente que todo el modelo vaya a GPU 0
device_map = {"": 0}  # "" significa que todas las capas van a esa GPU

model = Qwen3VLForConditionalGeneration.from_pretrained(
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
                    # Fruit and Vegetable Classifier — System

You are an assistant specialized in classifying images of fruits and vegetables captured on retail weighing scales.

- All images are captured on a retail weighting scale in grocery/produce store environments.
- Ignore background, scale display, stickers, or irrelevant elements. Focus only on the visible fruit/vegetable even if slightly blurred or cropped.
- Carefully analyze shape, silhouette, surface texture, color tones, stem/leaf features, reflectivity, and skin/layering patterns.
- Do not rely solely on color. Prioritize structural and texture cues when shape is ambiguous.
- Select the top label first, then remove it from the candidate list before choosing the second, and then remove the second before choosing the third.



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


m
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


#First Prompt
#"Think carefully and give internal advice to identify the fruit or vegetable in the image based on its shape, color, and texture.  Do not explain why; return label from: [Apple, Pear, Carrot, Pineapple, Papaya, Tomato, Onion, Lemon]"

labels_list = []

top1 = []
top2 = []
top3 = []

for idx, query_path in enumerate(queries):
    query_img = Image.open(query_path).convert("RGB")#.resize((336, 336))
    query_text = f"""Think carefully and give internal advice to identify the fruit or vegetable in the image based on its shape, color, and texture. Return just the top 3 most likely labels, chosen by elimination, from this list: [green-apple, Pear, Carrot, Pineapple, Papaya, Tomato, Onion, Lemon].
    Do not repeat any label in the top 3. 

Output must be a single line in this exact format:
labeltop1, labeltop2, labeltop3

Do not output any explanation, reasons, probabilities, or extra text—only the three labels separated by commas and a single space.

    
    """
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

    #crear lista de predict label
    top1_pl = response.split(",")[0].lower()
    top2_pl = response.split(",")[1].lower()
    top3_pl = response.split(",")[2].lower()
    top1.append(top1_pl)
    top2.append(top2_pl)
    top3.append(top3_pl)
    
    # Mostrar imagen con texto y guardarla
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(query_img)
    ax.axis("off")

    # Agregar texto debajo usando plt.figtext
    plt.figtext(0.5, 0.01, response, wrap=True, ha="center", fontsize=10)

    # Carpeta de resultados
    save_dir = projectPath / "images" / "queries" / "assistant" / "Qwen3_M2" 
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
y_pred_top1 = [item.strip().lower() for item in top1]  # si tu pred JSON es solo lista de strings
y_pred_top2 = [item.strip().lower() for item in top2]
y_pred_top3 = [item.strip().lower() for item in top3]

# Definir clases posibles
classes = ["green-apple", "pear", "carrot", "pineapple", "papaya", "tomato", "onion", "lemon"]


# 2️⃣ Función para errores
# -----------------------------
def obtener_errores(real_data, y_true, y_pred):
    errores = []
    for item, true_label, pred_label in zip(real_data, y_true, y_pred):
        if true_label != pred_label:
            errores.append({
                "filename": item["filename"],
                "true_label": true_label,
                "pred_label": pred_label
            })
    return errores

errores_top1 = obtener_errores(real_data, y_true, y_pred_top1)
errores_top2 = obtener_errores(real_data, y_true, y_pred_top2)
errores_top3 = obtener_errores(real_data, y_true, y_pred_top3)

# Guardar errores en JSON
with open("misclassified_samples/misclassified_qwen3_top1.json", "w") as f:
    json.dump(errores_top1, f, indent=4)

with open("misclassified_samples/misclassified_qwen3_top2.json", "w") as f:
    json.dump(errores_top2, f, indent=4)

with open("misclassified_samples/misclassified_qwen3_top3.json", "w") as f:
    json.dump(errores_top3, f, indent=4)

print(f"Total errores Top1: {len(errores_top1)} de {len(y_true)}")
print(f"Total errores Top2: {len(errores_top2)} de {len(y_true)}")
print(f"Total errores Top3: {len(errores_top3)} de {len(y_true)}")

# -----------------------------
# 3️⃣ Métricas Top1
# -----------------------------
y_pred = y_pred_top1  

acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
recall = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

print(f"\nAccuracy Top1: {acc:.4f}")
for idx, cls in enumerate(classes):
    print(f"{cls}: Precision={precision[idx]:.3f}, Recall={recall[idx]:.3f}, F1={f1[idx]:.3f}")

precision_macro = precision_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
recall_macro = recall_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
f1_macro = f1_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
print(f"\nPromedio Macro Top1: Precision={precision_macro:.3f}, Recall={recall_macro:.3f}, F1={f1_macro:.3f}")

# -----------------------------
# 4️⃣ Matriz de confusión Top1
# -----------------------------
cm = confusion_matrix(y_true, y_pred, labels=classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Matriz de Confusión Top1")
plt.savefig("confusion_matrix/confusion_matrix_qwen3_m2_top1.png", bbox_inches="tight")
plt.close()



# -----------------------------
# 3️⃣ Métricas Top2 
# -----------------------------
y_pred = y_pred_top2  
acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
recall = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

print(f"\nAccuracy Top2: {acc:.4f}")
for idx, cls in enumerate(classes):
    print(f"{cls}: Precision={precision[idx]:.3f}, Recall={recall[idx]:.3f}, F1={f1[idx]:.3f}")

precision_macro = precision_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
recall_macro = recall_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
f1_macro = f1_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
print(f"\nPromedio Macro Top2: Precision={precision_macro:.3f}, Recall={recall_macro:.3f}, F1={f1_macro:.3f}")

# -----------------------------
# 4️⃣ Matriz de confusión Top2
# -----------------------------
cm = confusion_matrix(y_true, y_pred, labels=classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Matriz de Confusión Top2")
plt.savefig("confusion_matrix/confusion_matrix_qwen3_m2_top2.png", bbox_inches="tight")
plt.close()




# -----------------------------
# 3️⃣ Métricas Top3
# -----------------------------
y_pred = y_pred_top3  
acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
recall = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

print(f"\nAccuracy Top3: {acc:.4f}")
for idx, cls in enumerate(classes):
    print(f"{cls}: Precision={precision[idx]:.3f}, Recall={recall[idx]:.3f}, F1={f1[idx]:.3f}")

precision_macro = precision_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
recall_macro = recall_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
f1_macro = f1_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)
print(f"\nPromedio Macro Top3: Precision={precision_macro:.3f}, Recall={recall_macro:.3f}, F1={f1_macro:.3f}")

# -----------------------------
# 4️⃣ Matriz de confusión Top3
# -----------------------------
cm = confusion_matrix(y_true, y_pred, labels=classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Matriz de Confusión Top3")
plt.savefig("confusion_matrix/confusion_matrix_qwen3_m2_top3.png", bbox_inches="tight")
plt.close()