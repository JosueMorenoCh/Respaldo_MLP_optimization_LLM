import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


import vec2text
import torch
from transformers import AutoModel, AutoTokenizer


DEVICE = torch.device("cuda")


def get_gtr_embeddings(text_list, encoder, tokenizer):

    inputs = tokenizer(
        text_list,
        return_tensors="pt",
        max_length=300,
        truncation=True,
        padding="max_length",
    )

    # SOLO los tensores van a GPU
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        model_output = encoder(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

        hidden_state = model_output.last_hidden_state
        embeddings = vec2text.models.model_utils.mean_pool(
            hidden_state, inputs["attention_mask"]
        )

    return embeddings


# ======================
# Modelos
# ======================
encoder = AutoModel.from_pretrained(
    "sentence-transformers/gtr-t5-base"
).encoder.to(DEVICE)

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/gtr-t5-base"
)

corrector = vec2text.load_pretrained_corrector(
    "gtr-base"
)


# ======================
# Inferencia
# ======================
embeddings = get_gtr_embeddings(
    [
        "You are an expert in social media analysis from Twitter, your task is to analyze the given text and generate three independent classification hypotheses of what sentiment it expresses",
        "Carefully consider the following aspects: emotional polarity, communicative intent, emotional intensity, pragmatic tone, implicit context and unstated assumptions"
    ],
    encoder,
    tokenizer,
)

print(embeddings)

print(
    vec2text.invert_embeddings(
        embeddings=embeddings,
        corrector=corrector,
        num_steps=300,
        sequence_beam_width=6,
    )
)
