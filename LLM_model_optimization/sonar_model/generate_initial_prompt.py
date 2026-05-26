from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
from sonar.inference_pipelines.text import EmbeddingToTextModelPipeline

import torch


t2vec_model = TextToEmbeddingModelPipeline(
    encoder="text_sonar_basic_encoder",
    tokenizer="text_sonar_basic_encoder"
)

sentences = [
    'Provide a semantic characterization of the text. Expand and describe the semantic, emotional, contextual, and stylistic information conveyed by the content, including communicative intent, implicit meaning, and relevant semantic attributes, while preserving the original meaning of the text.'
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

SAVE_PATH = "embeddings_x0.pt"

torch.save(
    {
        "embeddings": embeddings.cpu()
    },
    SAVE_PATH
)