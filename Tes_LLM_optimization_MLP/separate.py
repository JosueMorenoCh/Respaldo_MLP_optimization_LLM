import json
import random
import os

# --- CONFIGURACIÓN ---
# Pon aquí la ruta de tu archivo gigante actual
ARCHIVO_ORIGINAL = "/data/VLM/Test_VLMs_FruVer/Data_response_emb_llm.json" 

# Donde quieres guardar los nuevos archivos
DIRECTORIO_SALIDA = "/data/VLM/Test_VLMs_FruVer/Tes_LLM_optimization_MLP"
SEED = 42  # El número mágico para que la mezcla sea siempre igual

def separar_datos():
    print(f"Leyendo {ARCHIVO_ORIGINAL}...")
    
    datos = []
    
    # 1. Cargar todo el archivo en memoria
    with open(ARCHIVO_ORIGINAL, 'r') as f:
        for linea in f:
            if linea.strip(): # Ignorar líneas vacías
                datos.append(json.loads(linea))
    
    print(f"Total de datos encontrados: {len(datos)}")
    
    # 2. Barajar (Shuffle) con semilla fija
    #random.seed(SEED)
    #random.shuffle(datos)
    
    # 3. Calcular el corte (80% - 20%)
    indice_corte = int(len(datos) * 0.8)
    
    datos_train = datos[:indice_corte]
    datos_val = datos[indice_corte:]
    
    # 4. Guardar los dos archivos nuevos
    ruta_train = os.path.join(DIRECTORIO_SALIDA, "train.json")
    ruta_val = os.path.join(DIRECTORIO_SALIDA, "val.json")
    
    # Función auxiliar para guardar
    def guardar_jsonl(lista_datos, ruta):
        with open(ruta, 'w') as f:
            for item in lista_datos:
                f.write(json.dumps(item) + "\n")
                
    guardar_jsonl(datos_train, ruta_train)
    guardar_jsonl(datos_val, ruta_val)
    
    print("-" * 30)
    print(f"✅ ¡Listo! Archivos generados:")
    print(f"📁 TRAIN (80%): {ruta_train} ({len(datos_train)} datos)")
    print(f"📁 VAL   (20%): {ruta_val} ({len(datos_val)} datos)")
    print("-" * 30)

if __name__ == "__main__":
    separar_datos()