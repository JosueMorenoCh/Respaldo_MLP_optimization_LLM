from transformers import AutoTokenizer, AutoModelForCausalLM

from PIL import Image
from pathlib import Path

import vec2text
import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json

from tqdm import tqdm
from datetime import datetime


projectPath = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/test_samples_6600"
)

resultPath = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_6600"
)


with open(
    "inversion_parts_sonar.txt",
    "r",
    encoding="utf-8"
) as f:

    prompt = f.readline().strip()


print(prompt)


MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"

#MODEL_PATH = "Qwen/Qwen3-4B-Thinking-2507"

#MODEL_PATH = "Qwen/Qwen3-8B"

#MODEL_PATH = "Qwen/Qwen3-4B-Instruct-2507-FP8"

#MODEL_PATH = "Qwen/Qwen3.5-9B"

#MODEL_PATH = "mistralai/Mistral-7B-v0.3"

#MODEL_PATH = "mistralai/Mistral-7B-Instruct-v0.2"

#MODEL_PATH = "meta-llama/Meta-Llama-3.1-8B-Instruct"

#MODEL_PATH = "mistralai/Mistral-7B-Instruct-v0.3"


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

tokenizer.padding_side = "right"

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

#print(model)


def extract_id(path):

    return int(path.stem.split("_")[2])


files = sorted(
    projectPath.glob("*.txt"),
    key=extract_id
)

print(f"Total archivos: {len(files)}")


gc.collect()

torch.cuda.empty_cache()


def decodificar_vector(
    vector,
    model,
    tokenizer
):

    """
    Toma un vector (o lote de vectores)
    y encuentra la palabra más cercana
    en el vocabulario.
    """

    # 1. Obtenemos la matriz de embeddings original
    # (El Diccionario)

    # [151936, 4096]

    embedding_matrix = model.model.language_model.embed_tokens.weight

    # 2. Calculamos la similitud
    # (Producto Punto)

    # Esto compara tu vector contra TODAS
    # las palabras del diccionario

    # vector: [1, 4096]
    # @ matrix.T: [4096, 151936]
    # -> logits: [1, 151936]

    logits = torch.matmul(
        vector,
        embedding_matrix.T
    )

    # 3. Buscamos el ganador

    token_id = torch.argmax(
        logits,
        dim=-1
    )

    # 4. Decodificamos a texto

    texto = tokenizer.decode(token_id)

    return texto, token_id.item()


#text: . Provide a semantic characterization.


#model = torch.compile(model)

BATCH_SIZE = 64

for i in tqdm(
    range(0, len(files), BATCH_SIZE)
):

    batch_files = files[i:i+BATCH_SIZE]

    batch_messages = []

    batch_sample_ids = []

    for file_path in batch_files:

        sample_id = extract_id(file_path)

        text = file_path.read_text(
            encoding="utf-8"
        ).strip()

        messages = [
            {
                "role": "user",
                "content": f"""
<instructions>
{prompt}
</instructions>

<text>
{text}
</text>

Apply the instructions to the text.
"""
            }
        ]

        batch_messages.append(messages)

        batch_sample_ids.append(sample_id)

    inputs = tokenizer.apply_chat_template(
        batch_messages,
        add_generation_prompt=True,
        tokenize=True,
        padding=True,
        truncation=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    input_lengths = inputs["attention_mask"].sum(dim=1)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True
        )

    generated_sequences = []

    for j in range(len(batch_files)):

        input_len = input_lengths[j].item()

        # SOLO tokens generados
        generated_sequences.append(
            outputs[j, input_len:]
        )

    responses = tokenizer.batch_decode(
        generated_sequences,
        skip_special_tokens=True
    )

    for file_path, sample_id, response in zip(
        batch_files,
        batch_sample_ids,
        responses
    ):

        print(response)

        out_name = f"query_{file_path.name.replace('test_sample_', '')}"

        out_path = resultPath / out_name

        out_path.write_text(
            response,
            encoding="utf-8"
        )

        print(f"Guardada query {sample_id+1}")

"""for file_path in tqdm(files):

    sample_id = extract_id(file_path)

    text = file_path.read_text(
        encoding="utf-8"
    ).strip()

    messages = [
        {
            "role": "user",
            "content": f
<instructions>
{prompt}
</instructions>

<text>
{text}
</text>

Applied the instructions to the text.

        }
    ]

    #print(messages)

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    #inputs["input_ids"][:, 0:21] = 220


    # ==========================================
    # 🕵️‍♂️ INSPECTOR DE TOKENS (DEBUGGER)
    # ==========================================

    print("\n" + "="*50)
    print("🔍 ANALIZANDO ESTRUCTURA DE INPUT_IDS")
    print("="*50)

    # Tomamos la primera secuencia del batch
    # (usualmente batch=1)

    # Asegúrate de que inputs["input_ids"]
    # esté en CPU para iterar rápido

    ids_to_print = inputs["input_ids"][0].cpu().numpy()

    special_ids_set = set(tokenizer.all_special_ids)

    print(f"{'IDX':<6} | {'ID':<8} | {'TIPO':<10} | {'TOKEN DECODIFICADO'}")

    print("-" * 60)

    for i, tid in enumerate(ids_to_print):

        # Decodificar el token individualmente
        # manteniendo los especiales visibles

        token_str = tokenizer.decode(
            [tid],
            skip_special_tokens=False
        )

        # Determinar si es especial o texto

        if tid in special_ids_set:

            tipo = "🛑 SPECIAL"

            # Limpiamos el string para que se vea bien
            # (repr muestra \n y espacios)

            content = repr(token_str)

        else:

            tipo = "📝 TEXTO"

            content = repr(token_str)

        # IMPRIMIR

        # (Opcional: Si quieres ver SOLO donde cambia
        # de texto a imagen, descomenta los ifs)

        print(f"{i:<6} | {tid:<8} | {tipo:<10} | {content}")

    print("="*50 + "\n")
    


    prompt_len = inputs["input_ids"].shape[-1]

    print(prompt_len)


    with torch.no_grad():

        #inputs["input_ids"][:, 3:19] = 220

        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )


    response_ids = outputs[0][prompt_len:]

    #print(tokenizer.decode(response_ids, skip_special_tokens=True))

    response = tokenizer.decode(
        response_ids,
        skip_special_tokens=True
    )

    print(response)


    out_name = f"query_{file_path.name.replace('test_sample_', '')}"

    out_path = resultPath / out_name

    out_path.write_text(
        response,
        encoding="utf-8"
    )

    print(
        f"Guardada la query {sample_id+1} en {out_path}"
    )

    messages.pop()"""