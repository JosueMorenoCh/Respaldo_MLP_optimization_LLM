import torch
from pathlib import Path
from datetime import datetime
from transformers import M2M100ForConditionalGeneration, NllbTokenizer
from transformers.modeling_outputs import BaseModelOutput

now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

output_file = Path("inversion_parts_sonar_20.txt")
output_file_h = Path("inversion_parts_history_sonar_20.txt")

data = torch.load("embeddings_sonar_spsa_20.pt")

embeddings = data["embeddings"].to("cuda")

print(embeddings.shape)
print(embeddings)

# Load model and tokenizer
model = M2M100ForConditionalGeneration.from_pretrained("raxtemur/SONAR_200_text_decoder")
tokenizer = NllbTokenizer.from_pretrained("raxtemur/SONAR_200_text_decoder")

model = model.to("cuda")
# Prepare encoder outputs|
print("Original shape:", embeddings.shape)

# Convertir a (1, 1, hidden_dim)
if embeddings.dim() == 1:
    embeddings = embeddings.unsqueeze(0).unsqueeze(1)
elif embeddings.dim() == 2:
    embeddings = embeddings.unsqueeze(0)

print("Final shape:", embeddings.shape)

encoder_outputs = BaseModelOutput(last_hidden_state=embeddings)

# Generate text
target_lang = "eng_Latn"
forced_bos_token_id = tokenizer.convert_tokens_to_ids(target_lang)

generated_ids = model.generate(
    encoder_outputs=encoder_outputs,
    forced_bos_token_id=forced_bos_token_id,
    max_length=500,
    num_beams=100
)

text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
print(text)

with open(output_file, "w", encoding="utf-8") as f:
    f.write(text[0])
    
with open(output_file_h, "a", encoding="utf-8") as f:
    f.write(now + "\n")
    f.write(text[0] + "\n")
    f.write("\n")

