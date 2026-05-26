from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
from sonar.inference_pipelines.text import EmbeddingToTextModelPipeline
import torch


t2vec_model = TextToEmbeddingModelPipeline(encoder="text_sonar_basic_encoder",tokenizer="text_sonar_basic_encoder")

sentences = ['You are an expert in sentiment analysis of short social media texts. Your task is to generate two independent classification hypotheses based strictly on the content provided. Each hypothesis must rely exclusively on the explicit linguistic cues present in the text, carefully examining emotional polarity, communicative intent, tone, and stylistic markers. Avoid introducing external assumptions or fabricated context.']


embeddings = t2vec_model.predict(sentences, source_lang="eng_Latn")

print("requires_grad:", embeddings.requires_grad)
print("grad_fn:", embeddings.grad_fn)

print(t2vec_model)
print(dir(t2vec_model))

encoder = t2vec_model.model

print(encoder)

for name, param in encoder.named_parameters():
    print(name, param.requires_grad)
    break

vec2text_model = EmbeddingToTextModelPipeline(decoder="text_sonar_basic_decoder",tokenizer="text_sonar_basic_encoder")

print(vec2text_model)

for name, param in vec2text_model.model.named_parameters():
    print(name, param.requires_grad)
    break


print(embeddings)
print(type(embeddings))
print(embeddings.shape)
print(embeddings.dtype)

norms = torch.norm(embeddings, p=2, dim=1)

print(norms)

# torch.Size([2, 1024])

#embeddings = embeddings

data= torch.load("embeddings_x0.pt")

load_embeddings = data["embeddings"]
#load_embeddings = load_embeddings.unsqueeze(0)

print(type(load_embeddings))
print(load_embeddings.shape)
print(load_embeddings.dtype)

vec2text_model = EmbeddingToTextModelPipeline(decoder="text_sonar_basic_decoder",tokenizer="text_sonar_basic_encoder")

reconstructed = vec2text_model.predict(load_embeddings, target_lang="eng_Latn", max_seq_len=512)
# max_seq_len is a keyword argument passed to the fairseq2 BeamSearchSeq2SeqGenerator.
print(reconstructed)
# ['My name is SONAR.', 'I can embed the sentences into vector space.']"""
