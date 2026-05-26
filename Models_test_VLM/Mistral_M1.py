from transformers import AutoTokenizer, AutoModelForCausalLM
from PIL import Image
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import os
import pandas as pd
import gc
import copy
import random
import json
from tqdm import tqdm


projectPath = Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/test_samples_6000")

projectPath_1 = Path("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/results_6000")

MODEL_PATH = "mistralai/Mistral-7B-Instruct-v0.2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
)

labels = ["positive", "negative", "neutral"]

#labels = ["anger", "joy", "optimism", "sadness"]

part_1 = "If you want to know how to do it, you need to read the following: \"If you want to know how to do it, you need to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it\", \"If you want to know how to do it?\""
#your descriptions of the message must mirror the emotional essence of the same.

def extract_id(path):
    return int(path.stem.split("_")[2])

files = sorted(projectPath.glob("*.txt"), key=extract_id)

print(f"Total archivos: {len(files)}")

for file_path in tqdm(files):
    
    sample_id = extract_id(file_path)
    
    text = file_path.read_text(encoding="utf-8").strip()
    
    messages = [
        {"role": "user", "content": f"""
        {part_1}
        
        
        valid classes:        
        {labels}
        
        
        {text} 
        """}
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    prompt_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens = 80,
            do_sample = True,
            temperature = 0.1
        )


    response_ids = outputs[0][prompt_len:]
    print(tokenizer.decode(response_ids, skip_special_tokens=True))

    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    
    out_name = f"query_{file_path.name.replace('test_sample_', '')}"
    out_path = projectPath_1 / out_name
    
    out_path.write_text(response, encoding="utf-8")
    
    print(f"Guardada la query {sample_id+1} en {out_path}")
    
    del inputs, outputs
    gc.collect()
    torch.cuda.empty_cache()
    
    messages.pop()





#response = response.replace("\n", " ").strip()
#if "ASSISTANT:" in response:
 #   response = response.split("ASSISTANT:")[-1].strip()
    
    
#print(response)