import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json

from transformers import AutoTokenizer, Gemma3Processor,AutoProcessor, Qwen3VLForConditionalGeneration, Gemma3ForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
from PIL import Image
from pathlib import Path

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

projectPath = Path("/data/VLM/Test_VLMs_FruVer")


# Carpeta de queries
query_dir = projectPath / "images" / "queries" / "user2"
queries = sorted(
    query_dir.glob("*.jpg"),
    key=lambda x: int(x.stem.replace("test_sample", ""))
)

# ------------------------------
# 1. Cargar modelo, processor y tokenizer de GENERADOR
# ------------------------------
MODEL_PATH = "google/gemma-3-12b-it"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
DEVICE = "cuda:0"

# Indica explícitamente que todo el modelo vaya a GPU 0
device_map = {"": 0}  # "" significa que todas las capas van a esa GPU

model = Gemma3ForConditionalGeneration.from_pretrained(
MODEL_PATH, 
torch_dtype=torch.bfloat16,       
device_map="auto",         # reparte en varias GPUs / CPU
)
#model.to(DEVICE)

#processor = AutoProcessor.from_pretrained(MODEL_PATH)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
#print("Longitud máxima de tokens:", model.language_model.config.max_position_embeddings)

# 1. Cargar modelo, processor y tokenizer de EVALUATOR

MODEL_PATH_eva = "Qwen/Qwen3-VL-8B-Instruct"
tokenizer_eva = AutoTokenizer.from_pretrained(MODEL_PATH_eva)

model_eva = Qwen3VLForConditionalGeneration.from_pretrained(
MODEL_PATH_eva, 
torch_dtype=torch.bfloat16,       
device_map="auto",         # reparte en varias GPUs / CPU
)
#model.to(DEVICE)

#processor = AutoProcessor.from_pretrained(MODEL_PATH)
processor_eva = AutoProcessor.from_pretrained(MODEL_PATH_eva)
# ------------------------------
# 4. Construir conversación con ejemplos
# ------------------------------

labels_lists_3 = ["green-apple","Pear", "Carrot", "Pineapple", "Papaya",
               "Tomato", "Onion", "Lime", "grapefruit",
               "arracacha", "avocado", "red-apple"]
labels_str_1 = "[" + ", ".join(labels_lists_3) + "]"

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

Your task is to analyze the <image> and propose five independent classification hypotheses of what fruit or vegetable it depicts, from the <Valid Classes>.

<Valid Classes>:
{labels_str_1}

### Image Context

- Items are fully matured or ripening, showing their typical market appearance — edible, appealing to consumers, and ready for retail sale.

Follow this cognitive reasoning workflow tasks:

### 1. Perception and Segmentation
- **Isolate the Object of Interest:** Identify the primary foreground object(s) intended for classification.
- **Discard Noise:** Ignore irrelevant contextual information such as backgrounds, hands, reflections, scale surfaces, and lighting variations.
- During this task do not assume any specific <prediction label>

### 2. Feature Extraction (Visual Analysis)
Build a structured <feature profile> of the object's observable characteristics:
- **Shape and Silhouette:** What is its fundamental geometric structure? (e.g., spherical, pyriform, conical, oblong).
- **Color and Tonality:** Identify the dominant color and overall tonality. Is it uniform, mottled, or patched (indicating ripeness)?
    Treat color as a reliable compensatory cue when the shape is ambiguous.
- **Surface Texture:** Describe how light interacts with the surface (e.g., smooth, shiny, porous, rough, matte).
    Texture helps differentiate visually similar items
    Compare the skin granularity: fine-pored and smooth, coarse-pored or uneven.
- During this task do not assume any specific <prediction label>

### 3. Hypothesis generation
Generate **five most likely hypotheses**
Each hypothesis must only contain the <prediction label> follow by a concise and succinct <summary> containing all relevant points from all the information obtained during the Perception and Segmentation, and Feature Extraction tasks, with emphasis on using the <feature profile> information.
Each hypothesis must:
- Be written confidently, as if it were the correct classification.
- Be independent — not a correction or revision of others.
- Use only labels from the <Valid Classes> list below.
- Never introduce labels outside that list.
- Base all reasoning strictly on visual evidence from the <image>. 

### 4. Conclusion (Verbalized Output)
- **Output Format (STRICT):** Your response MUST ONLY be a structured list in the following format, including only the <prediction label> and <summary> for each hypothesis, obtain during the previous tasks. Do not add any conversational text or extra explanation.
Use the following output format:
Hypothessis i: <prediction label> | <summary> 

"""
            }
        ]
    }
]



conversation_evaluator = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": 
                    f"""# FRUIT AND VEGETABLE CLASSIFICATION EVALUATOR
## System Instructions


You are an **evaluation expert** trained to assess visual classification hypotheses for fruits and vegetables.  
Your role is **not** to classify the image directly, but to **compare and evaluate** the given hypotheses.

You must determine **which hypothesis (H1–H5)** provides the **most coherent and visually consistent explanation** of what appears in the image.

## Evaluation Objective

Your analysis should:

1. **Consider all hypotheses equally at the start** — do not assume any is correct until evaluated.  
2. **Compare their reasoning quality** based on visual and descriptive consistency.  
3. Identify **strengths and weaknesses** of each (color match, shape accuracy, texture realism).  
4. Choose the **single hypothesis** that best aligns with the visual evidence and the given justifications.  
5. Explain briefly **why it was selected**, focusing on comparative reasoning rather than personal judgment.

## Evaluation Framework

When reviewing H1-H5:

- **Visual Alignment:**  
  Does the described appearance (shape, color, texture) align with what is seen in the image?

- **Conceptual Accuracy:** Does the proposed label semantically fit the object described and observed?

- **Persuasive Coherence:** Does the hypothesis sound precise, complete, and visually credible?

- **Comparative Strength:** Which hypothesis stands out as the most accurate and least contradicted by visual evidence?

## Output Format (STRICT)

Respond only in the following structure:

Winner: [H#] — [class name]
Reason: [concise explanation comparing the strengths that justify why this hypothesis is superior]
                    

"""
            }
        ]
    }
]

"""

# FRUIT AND VEGETABLE CLASSIFICATION EVALUATOR
## System Instructions

You are an expert evaluator specializing in **visual comparative reasoning classification** of fruits and vegetables placed on retail weighing scales.

You will receive 5 hypo:
1. The **original image** of a fruit or vegetable.
2. A list of **four candidate hypotheses (H1-H4)**, each consisting of:
   - A proposed **label**
   - A **Hypothesis** for the proposed label.

Your task is to **analyze these four hypotheses**, evaluate their internal consistency with the visual evidence in the image, and **select the single hypothesis that best fits the object**.

Do NOT perform a new visual classification of the image.
Focus on how each justification interprets the visual features, not on reinterpreting them yourself.
Evaluate each one **independently and impartially**, without assuming that H1 is stronger than H4 or vice versa.

### Evaluation Workflow

#### 1. Hypothesis Consistency Assessment
For each candidate (H1-H4):
- Evaluate how well the justification matches the observed features.
- Identify any inconsistencies, exaggerations, or reasoning gaps.
- Estimate the **visual plausibility** of the label (not a numerical score, just reasoning weight).

#### 2. Comparative Reasoning
- Compare all hypotheses against one another.
- Eliminate hypotheses with weaker reasoning or poor feature-label alignment.
- Prefer the hypothesis whose justification provides:
  - The clearest and most logically consistent reasoning, and  
  - The best alignment between described evidence and proposed label.
---

### 3. Final Decision and Explanation
- Select **the single most plausible hypothesis** — the one that provides the **strongest, most internally consistent explanation** supported by the visual evidence.
- Write a **short evaluative explanation** that compares the reasoning of the winning hypothesis versus the weaker ones (e.g., “H3 provides the most coherent link between shape and color, while others exaggerate or miss key features.”).
- The explanation must refer to the *justifications*, not restate what is visible in the image.

---

### Output Format (STRICT)
You must respond **only** in the following structure — nothing else before or after:


Chosen Label; Short reasoning based on strongest evidence




                    #FRUIT AND VEGETABLE CLASSIFICATION CONFIDENCE EVALUATOR

## System Instructions

You are an expert **visual auditor** that evaluates the reliability of fruit and vegetable classifications produced by another system.


You will be provided with:

- an <image> of a fruit or vegetable,
- a proposed <label>,
- and the classifier's <explanation> for that label.

Format received:
<label>;<explanation>

Do NOT analyze the image again.

Your task is only to evaluate how strong, coherent, and evidence-based the explanation is.

---

### 1. Confidence Assessment

- Based on the <image> and the <explanation>, assign a confidence level:
  - **High**: The <label> and <explanation> are fully supported by the <image>.
  - **Medium**: The <label> mostly matches the <image>, but some features are ambiguous or unexplained.
  - **Low**: The <label> is likely incorrect or the <explanation> does not match the visual features in the <image>.

### 2. Output Format

Respond **strictly** in the following format (no extra words):

    <label>;confidence

"""

labels_list = []
confidence_list = []

# Ejemplo de mapeo
fruit_synonyms = {
    "green-apple": ["Granny smith apple", "Malus domestica", "green-apple"],
    "red-apple": ["Gala apple", "Malus domestica", "red-apple"],
    "pear": ["Pear", "Pyrus communis"],
    "carrot": ["Carrot", "Daucus carota"],
    "pineapple": ["Pineapple", "Ananas comosus"],
    "papaya": ["Papaya", "Carica papaya"],
    "tomato": ["Tomato", "Solanum lycopersicum"],
    "onion": ["Onion", "Allium cepa"],
    "lime": ["Lime", "Citrus aurantifolia"],
    "grapefruit": ["grapefruit", "Citrus paradisi"],
    "arracacha": ["arracacha", "Arracacia xanthorrhiza"],
    "avocado": ["avocado", "Persea americana"]
}

for idx, query_path in enumerate(queries):
    query_img = Image.open(query_path).convert("RGB")#.resize((336, 336))
    query_text = f"""Think step by step and classify the object in the provided image according to the system instructions."""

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
            max_new_tokens=200,         
            do_sample=False,           # greedy search = menos memoria
            use_cache=True,      # activa caching eficiente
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

    #label_generator = response.split(";")[0]
    #explanation_generator = response.split(";")[1]
    
    #print(label_generator)
    
    #Evaluator prompt
    query_img_ev = Image.open(query_path).convert("RGB")#.resize((336, 336))
    query_text_ev = f"""Think step by step and evaluate the following five classification hypotheses in {response} for the given image."""

    # Añadir turno de evaluación
    conversation_evaluator.append({
        "role": "user",
        "content": [
            {"type": "image", "image": query_img_ev},
            {"type": "text", "text": query_text_ev}
        ]
    })
    
    inputs_eva = processor_eva.apply_chat_template(
    conversation_evaluator,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
    )

    with torch.no_grad():
        outputs_eva = model_eva.generate(
            **inputs_eva,
            max_new_tokens=200,         
            do_sample=False,           # greedy search = menos memoria
            use_cache=True,      # activa caching eficiente
        )

    input_ids_eva = inputs_eva["input_ids"]#.to(DEVICE)
    output_ids_eva = outputs_eva[0]

    # Extraer solo los tokens generados nuevos
    new_tokens_eva = output_ids_eva[input_ids_eva.shape[1]:]
    response_eva = processor_eva.decode(new_tokens_eva, skip_special_tokens=True)
    #response = processor.decode(outputs[0], skip_special_tokens=True)

    # Limpiar respuesta
    response_eva = response_eva.replace("\n", " ").strip()
    if "ASSISTANT:" in response_eva:
        response_eva = response_eva.split("ASSISTANT:")[-1].strip()
    
    print(response_eva)
    #crear lista de predcit label
    #predit_label = label_generator
    #labels_list.append(predit_label)
    #confidence_list.append(response_eva.split(";")[1])
    # Mostrar imagen con texto y guardarla
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(query_img)
    ax.axis("off")

    # Agregar texto debajo usando plt.figtext
    plt.figtext(0.5, 0.01, response_eva, wrap=True, ha="center", fontsize=10)

    # Carpeta de resultados
    save_dir = projectPath / "images" / "queries" / "assistant" / "GE-EVA" 
    os.makedirs(save_dir, exist_ok=True)

    # Guardar en archivo
    save_path = os.path.join(save_dir, f"query_{idx+1}.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Guardada la query {idx+1} en {save_path}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(query_img)
    ax.axis("off")
    # Agregar texto debajo usando plt.figtext
    plt.figtext(0.5, 0.01, response, wrap=True, ha="center", fontsize=10)

    # Carpeta de resultados
    save_dir = projectPath / "images" / "queries" / "assistant" / "GE-EVA_m1" 
    os.makedirs(save_dir, exist_ok=True)

    # Guardar en archivo
    save_path = os.path.join(save_dir, f"query_{idx+1}.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Guardada la query {idx+1} en {save_path}")
    
    # Quitar el turno de evaluación para el siguiente query
    conversation.pop()
    conversation_evaluator.pop()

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
y_pred = [item.strip().lower() for item in labels_list]  
y_confidence = [item.strip().lower() for item in confidence_list]

# Definir clases posibles
classes = ["green-apple", "pear", "carrot", "pineapple", "papaya", "tomato", "onion", "lime",  "red-apple", "grapefruit", "arracacha", "avocado"]


# 5️⃣ Identificar imágenes con errores de clasificación
errores = []
for item, true_label, pred_label, confidence in zip(real_data, y_true, y_pred, y_confidence):
    if true_label != pred_label:
        errores.append({
            "filename": item["filename"],
            "true_label": true_label,
            "pred_label": pred_label,
            "confidence" : confidence
        })

# Mostrar resumen
print(f"\nTotal de errores: {len(errores)} de {len(y_true)} imágenes")

# Guardar en un JSON para revisar
with open("misclassified_samples/misclassified_samples_gen_eva.json", "w") as f:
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
plt.savefig("confusion_matrix/confusion_matrix_ge_eva.png", bbox_inches="tight")
plt.close()