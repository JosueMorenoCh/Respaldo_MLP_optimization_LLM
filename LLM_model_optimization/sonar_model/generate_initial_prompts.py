from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
import torch
import torch.nn.functional as F
import itertools

# ============================================================
# MODELO SONAR
# ============================================================

t2vec_model = TextToEmbeddingModelPipeline(
    encoder="text_sonar_basic_encoder",
    tokenizer="text_sonar_basic_encoder"
)

# ============================================================
# LISTA DE PROMPTS
# ============================================================

prompts = [

    "Provide a semantic characterization of the text, while preserving its original meaning.",

    "Expand the semantic interpretation of the text by analyzing its more important key aspects",

    "Briefly describe relevant aspect of the text, including semantic structure, emotional polarity, implied meaning, stylistic patterns, and contextual nuances.",

    "Extract and summarize the most important semantic and contextual elements expressed in the text",

    "Analyze the underlying meaning of the text and explain briefly the emotional, semantic, and communicative information conveyed through the language used.",

    "Generate a semantic description of the text, focusing on contextual interpretation, emotional content, stylistic choices, and implied intent.",
    
    "Interpret the text at a semantic level by identifying its main ideas, emotional cues, communicative objectives, and relevant contextual attributes.",
    
    "Provide a comprehensive semantic analysis of the text, including explicit meaning, implicit implications, tone, sentiment, and stylistic characteristics.", 
    
    "Explain the semantic content conveyed by the text, emphasizing emotional signals, contextual meaning, linguistic style, and inferred intentions.", 
    
    "Produce a semantic expansion of the text that captures its emotional tone, communicative purpose, implied context, and stylistic properties."
    
    

]

# ============================================================
# GENERAR Y GUARDAR EMBEDDINGS
# ============================================================

all_embeddings = []

for idx, prompt in enumerate(prompts):

    print(f"\nGenerando embedding {idx+1}")

    embeddings = t2vec_model.predict(
        [prompt],
        source_lang="eng_Latn"
    )

    print("Shape:", embeddings.shape)

    norms = torch.norm(embeddings, p=2, dim=1)
    print("Norm:", norms)

    # Guardar embedding
    save_path = f"embeddings_lamb{idx+1}.pt"

    torch.save(
        {
            "prompt": prompt,
            "embeddings": embeddings.cpu()
        },
        save_path
    )

    print(f"Guardado en: {save_path}")

    # guardar para comparación
    all_embeddings.append(embeddings)

# ============================================================
# COMPARAR SIMILITUD COSENO
# ============================================================

print("\n" + "="*60)
print("SIMILITUDES COSENO")
print("="*60)

all_ok = True

for (i, emb1), (j, emb2) in itertools.combinations(
    enumerate(all_embeddings),
    2
):

    # Normalizar
    emb1_norm = F.normalize(emb1, p=2, dim=1)
    emb2_norm = F.normalize(emb2, p=2, dim=1)

    # Cosine similarity
    similarity = torch.sum(emb1_norm * emb2_norm).item()

    similarity_percent = similarity * 100

    print(
        f"Embedding e{i+1} vs e{j+1} "
        f"-> {similarity_percent:.2f}%"
    )

    # Verificar rango deseado
    if not (50 <= similarity_percent <= 60):
        all_ok = False

# ============================================================
# RESULTADO FINAL
# ============================================================

print("\n" + "="*60)

if all_ok:
    print("TODOS los embeddings están entre 50% y 60%")
else:
    print("NO todos los embeddings cumplen el rango 50%-60%")

print("="*60)
