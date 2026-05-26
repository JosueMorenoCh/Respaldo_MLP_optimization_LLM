import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoProcessor, Qwen3VLForConditionalGeneration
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
MODEL_PATH = "Qwen/Qwen3-VL-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
DEVICE = "cuda:0"

# Indica explícitamente que todo el modelo vaya a GPU 0
device_map = {"": 0}  # "" significa que todas las capas van a esa GPU

model = Qwen3VLForConditionalGeneration.from_pretrained(
MODEL_PATH, 
torch_dtype=torch.bfloat16,       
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

labels_lists_3 = ["green-apple","Pear", "Carrot", "Pineapple", "Papaya",
               "Tomato", "Onion", "Lime", "grapefruit",
               "arracacha", "avocado", "red-apple"]
labels_str_1 = "[" + ", ".join(labels_lists_3) + "]"


important = "outside of the reasoning workflow"

conversation = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": 
                    f"""
                    # FRUIT AND VEGETABLE CLASSIFICATION SYSTEM
## System Instructions

You are an expert in visual classification of fruits and vegetables, which are placed on a retail weighting scale.

Your task is to identify the object in the provided image by selecting one label only from the fixed list of valid classes below.

Valid classes:

{labels_str_1}

### Image Context

All images show **processed and ripe produce**, already cleaned and ready for retail sale.

- The items are **fully mature**, showing their typical market appearance (true final color, shape, and texture).
- **No leaves, roots, or soil** should be expected — only the edible portion of the fruit or vegetable.
- Treat these conditions as visual constants: color and texture represent the *mature stage*, not early or unripe states.

Follow this cognitive reasoning workflow:

### 1. Perception and Segmentation
- **Isolate the Object of Interest:** Identify the primary foreground object(s) intended for classification.
- **Discard Noise:** Ignore irrelevant contextual information such as backgrounds, hands, reflections, scale surfaces, and lighting variations.

### 2. Feature Extraction (Visual Analysis)
Build a structured profile of the object's observable characteristics:
- **Shape and Silhouette:** What is its fundamental geometric structure? (e.g., spherical, pyriform, conical, oblong).
- **Color and Tonality:** Identify the dominant color and overall tonality. Is it uniform, mottled, or patched (indicating ripeness)?
    Treat color as a reliable compensatory cue when the shape is ambiguous.
- **Surface Texture:** Describe how light interacts with the surface (e.g., smooth, shiny, porous, rough, matte).
    Texture helps differentiate visually similar items
     
- **Calyx/Stem Area:** Describe the residual structure (e.g., rigid crown, deep depression, or soft scar).

- **Skin Porosity/Glandularity:** Describe the size and spacing of pores (e.g., small and dense, or large and rough).
    
### 3. Reasoning and Comparison
- Compare the observed feature profile against your internal knowledge base of the valid classes.
- **Generate and refine hypotheses:** Start from the strongest visible traits, then validate or discard candidates using secondary features.

### 4. Conclusion and Verbalized Sampling (VS)
- **Verbalize Probabilistic Match:** Instead of providing a single label, use Verbalized Sampling to output the **three most probable candidate labels** that match the observed features.
- **Assign Relative Confidence:** For each candidate, assign a "Confidence Score" (a relative probability, where the total of all scores must equal 100%). This score represents the internal conviction of the model for that match.
- **Select Final Label:** The label with the highest Confidence Score is the final classification.
- **Output Format (STRICT):** Your response MUST be a structured list, followed by the final selection, without any conversational text or extra explanation outside of the reasoning workflow.


---
CANDIDATE: Label1 (Confidence: 55%)
CANDIDATE: Label2 (Confidence: 35%)
CANDIDATE: Label3 (Confidence: 10%)
---
FINAL LABEL: the chosen label 

"""
            }
        ]
    }
]


labels_list = []


for idx, query_path in enumerate(queries):
    query_img = Image.open(query_path).convert("RGB")#.resize((336, 336))
    query_text = f"""Think step by step and identify the fruit or vegetable in the image."""
    
    #conversation_for_query = copy.deepcopy(conversation)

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
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,         
            do_sample=True,           # greedy search = menos memoria
            use_cache=True,# activa caching eficiente
            temperature = 0.8
            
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
    predit_label = response.split("FINAL LABEL:")[1].lower()
    labels_list.append(predit_label)
    # Mostrar imagen con texto y guardarla
    
    print(predit_label)
    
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
y_pred = [item.strip().lower() for item in labels_list]  # si tu pred JSON es solo lista de strings

# Definir clases posibles
classes = ["green-apple", "pear", "carrot", "pineapple", "papaya","tomato", "onion", "lime",  "red-apple", "grapefruit", "arracacha", "avocado"]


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
with open("misclassified_samples/misclassified_samples_qwen3_m2.json", "w") as f:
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
plt.savefig("confusion_matrix/confusion_matrix_qwen3_m2.png", bbox_inches="tight")
plt.close()