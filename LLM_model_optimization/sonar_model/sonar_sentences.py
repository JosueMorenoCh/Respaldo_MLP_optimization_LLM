from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
from sonar.inference_pipelines.text import EmbeddingToTextModelPipeline

import torch


t2vec_model = TextToEmbeddingModelPipeline(
    encoder="text_sonar_basic_encoder",
    tokenizer="text_sonar_basic_encoder"
)

sentences = [
    'Decompose the text into positive, negative, and neutral signals. Weigh conflicting cues carefully before reaching a classification.'
]

embeddings = t2vec_model.predict(
    sentences,
    source_lang="eng_Latn"
)

print(embeddings)

norms = torch.norm(
    embeddings,
    p=2,
    dim=1
)

print(norms)

# torch.Size([2, 1024])

print(embeddings)

SAVE_PATH = "embeddings_e3.pt"

torch.save(
    {
        "embeddings": embeddings.cpu()
    },
    SAVE_PATH
)


with open(
    "/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/SPSA_method/sentences.txt",
    "r"
) as file:

    for linea in file:

        line = linea.strip()

        print(line)