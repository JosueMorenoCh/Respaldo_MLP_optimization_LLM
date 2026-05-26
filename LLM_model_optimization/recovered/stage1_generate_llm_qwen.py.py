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


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

projectPath = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/test_samples_6600"
)

resultPath = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/testing_6600"
)

outputPath = Path(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/agrupated_results"
)

output_file_2 = outputPath / f"responses_{timestamp}.txt"


with open(
    "inversion_parts_sonar_20.txt",
    "r",
    encoding="utf-8"
) as f:

    prompt = f.readline().strip()


print(prompt)


MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)


#labels = ["positive", "negative", "neutral"]


"""
Your response MUST ONLY be a structured list in the following format,
including only the <prediction label> and <summary> for each hypotheses.

Do not add any conversational text.

Use the following output format :

Hypothese i: <prediction label> | <summary>
"""


def extract_id(path):

    return int(path.stem.split("_")[2])


files = sorted(
    projectPath.glob("*.txt"),
    key=extract_id
)

print(f"Total archivos: {len(files)}")


gc.collect()

torch.cuda.empty_cache()


for file_path in tqdm(files):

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

Applied the instructions to the text.
"""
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

    print(
        tokenizer.decode(
            response_ids,
            skip_special_tokens=True
        )
    )

    response = tokenizer.decode(
        response_ids,
        skip_special_tokens=True
    )

    #with open(output_file_2, "a", encoding="utf-8") as f:
    #    f.write("response:" + "\n")
    #    f.write(response + "\n")
    #    f.write("\n")

    out_name = f"query_{file_path.name.replace('test_sample_', '')}"

    out_path = resultPath / out_name

    out_path.write_text(
        response,
        encoding="utf-8"
    )

    print(
        f"Guardada la query {sample_id+1} en {out_path}"
    )

    del inputs, outputs

    gc.collect()

    torch.cuda.empty_cache()

    messages.pop()
