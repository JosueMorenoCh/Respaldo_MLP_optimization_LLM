"""
import os
import shutil

# rutas (ajusta según tu sistema)
ruta_origen = "/data/Datasets/tia_fruver_imgs/no_funda"
ruta_destino = "/data/Datasets/tia_fruver_imgs/clasificacion/no_funda"

os.makedirs(ruta_destino, exist_ok=True)

# obtener lista de archivos jpg
archivos = [f for f in os.listdir(ruta_origen) if f.lower().endswith(".jpg")]

# limitar a 5


for nombre in archivos:
    # extraer clase del nombre
    clase = nombre.split("_")[-1].replace(".jpg", "")
    
    # crear carpeta si no existe
    carpeta_clase = os.path.join(ruta_destino, clase)
    os.makedirs(carpeta_clase, exist_ok=True)
    
    # copiar archivo
    origen = os.path.join(ruta_origen, nombre)
    destino = os.path.join(carpeta_clase, nombre)
    shutil.copy2(origen, destino)
    
    print(f"✅ Copiado: {nombre} → {carpeta_clase}")

"""

import os
import pandas as pd


# ruta principal (ajusta esta)
ruta_principal = "/data/Datasets/tia_fruver_imgs/clasificacion/no_funda"

# extensiones válidas de imagen
extensiones = (".jpg", ".jpeg", ".png", ".bmp", ".gif")

# lista para guardar resultados
conteos = []
total_general = 0
carpetas_vistas = set()
duplicadas = []

# recorrer todas las subcarpetas
for carpeta in os.listdir(ruta_principal):
    ruta_carpeta = os.path.join(ruta_principal, carpeta)
    
    if os.path.isdir(ruta_carpeta):
        # verificar duplicados
        if carpeta in carpetas_vistas:
            duplicadas.append(carpeta)
        else:
            carpetas_vistas.add(carpeta)
        
        # contar imágenes dentro de la carpeta
        num_imagenes = sum(
            1 for f in os.listdir(ruta_carpeta)
            if f.lower().endswith(extensiones)
        )
        total_general += num_imagenes
        
        # guardar resultado
        conteos.append((carpeta, num_imagenes))

# ordenar de mayor a menor por cantidad
conteos.sort(key=lambda x: x[1], reverse=True)

# imprimir resultados ordenados
print("📊 Conteo de imágenes por carpeta (de mayor a menor):\n")
for carpeta, num in conteos:
    print(f"📁 {carpeta}: {num} imágenes")

print("\n📈 Total de imágenes en todas las carpetas:", total_general)

# mostrar si hay nombres duplicados
if duplicadas:
    print("⚠️ Carpetas duplicadas encontradas:", duplicadas)
else:
    print("✅ No hay carpetas duplicadas (todos los nombres son únicos).")



# === CONFIGURACIÓN ===
base_path = "/data/Datasets/tia_fruver_imgs/clasificacion"
csv_path = "/data/VLM/Test_VLMs_FruVer/code_descr(fruver48).csv"   # CSV con CÓDIGO y DESCRIPCIÓN
csv_salida = "/data/VLM/Test_VLMs_FruVer/code_descr(fruver).csv"   # CSV que vamos a generar

rutas = {
    "funda": os.path.join(base_path, "funda"),
    "no_funda": os.path.join(base_path, "no_funda"),
}
extensiones = (".jpg", ".jpeg", ".png", ".bmp", ".gif")

# === 1️⃣ LEER CSV ===
df = pd.read_csv(csv_path)
df["CÓDIGO"] = df["CÓDIGO"].astype(str).str.strip()
mapa_codigos = dict(zip(df["CÓDIGO"], df["DESCRIPCIÓN"]))

# === 2️⃣ CONTAR IMÁGENES EN CADA CARPETA ===
conteo = {}

for tipo, ruta_tipo in rutas.items():
    if not os.path.exists(ruta_tipo):
        print(f"⚠️ Ruta no encontrada: {ruta_tipo}")
        continue

    for clase in os.listdir(ruta_tipo):
        ruta_clase = os.path.join(ruta_tipo, clase)
        if not os.path.isdir(ruta_clase):
            continue

        num_imagenes = sum(
            1 for f in os.listdir(ruta_clase)
            if f.lower().endswith(extensiones)
        )

        if clase not in conteo:
            conteo[clase] = {"funda": 0, "no_funda": 0}
        conteo[clase][tipo] = num_imagenes

# === 3️⃣ UNIR CON CSV Y MAPEAR DESCRIPCIONES ===
resultados = []
resultados_pendiente = []
mapeados = 0
no_mapeados = 0

for clase, valores in conteo.items():
    f = valores.get("funda", 0)
    nf = valores.get("no_funda", 0)
    total = f + nf
    descripcion = mapa_codigos.get(clase)

    if descripcion:
        mapeados += 1
    else:
        no_mapeados += 1
        descripcion = "PENDIENTE"
        resultados_pendiente.append((clase, descripcion))
    
    resultados.append((clase, descripcion, f, nf, total))
    

# === 4️⃣ ORDENAR ===
resultados.sort(key=lambda x: x[4], reverse=True)

# === 5️⃣ IMPRIMIR BONITO EN CONSOLA ===
print("📊 Conteo y mapeo de clases (ordenado por total):\n")
for clase, desc, f, nf, total in resultados:
    print(f"🆔 {clase:<10} | funda: {f:<5} | no_funda: {nf:<5} | total: {total:<5} | {desc}")

print("\n" + "-" * 70)
print(f"✅ Clases mapeadas correctamente: {mapeados}")
print(f"⚠️ Clases sin coincidencia en CSV: {no_mapeados}")
print(f"📈 Total de clases analizadas:    {mapeados + no_mapeados}")

n = 20

# === 🆕 6️⃣ MOSTRAR CLASES CON ≥ 20 IMÁGENES ===
print(f"""\n🔥 Clases con {n} o más imágenes (total >= {n}):\n""")
for clase, desc, f, nf, total in resultados:
    if total >= n:
        print(f"✅ {clase:<10} | total: {total:<5} | funda: {f:<5} | no_funda: {nf:<5} | {desc}")



# === 🧠 7️⃣ MÉTRICAS DE CLASES CON ≥ 20 IMÁGENES ===
mas_n_no_funda = sum(1 for _, _, f, nf, _ in resultados if nf >= n)
mas_n_funda = sum(1 for _, _, f, nf, _ in resultados if f >= n)
mas_n_ambas = sum(1 for _, _, f, nf, _ in resultados if f >= n and nf >= n)
mas_n_almenos1 = sum(1 for _, _, f, nf, _ in resultados if f >= n or nf >= n)
mas_n_total = sum(1 for _, _, f, nf, total in resultados if total >= n)

print("\n" + "-" * 70)
print(f"📊 Estadísticas de clases con ≥ {n} imágenes:")
print(f"🟢 Clases con ≥{n} en no_funda:           {mas_n_no_funda}")
print(f"🟣 Clases con ≥{n} en funda:              {mas_n_funda}")
print(f"🔵 Clases con ≥{n} en ambas:              {mas_n_ambas}")
print(f"🟠 Clases con ≥{n} en al menos una:       {mas_n_almenos1}")
print(f"🔴 Clases con ≥{n} en total (funda+no):   {mas_n_total}")

# === 6️⃣ GUARDAR EN CSV (ORDENADO) ===
df_salida = pd.DataFrame(resultados_pendiente, columns=["CÓDIGO", "DESCRIPCIÓN"])
df_salida.to_csv(csv_salida, index=False, encoding="utf-8-sig")

print(f"\n💾 CSV guardado en: {csv_salida}")
print("   (ordenado de mayor a menor por cantidad total de imágenes)")

"""

# === 🆕 IMPRIMIR SOLO LAS CLASES SIN NOMBRE (PENDIENTES) ===
print("\n❗ Classes WITHOUT assigned names (no match in CSV):\n")
if len(resultados_pendiente) == 0:
    print("👍 All classes have assigned names.")
else:
    for clase, _ in resultados_pendiente:
        print(f"⚠️ {clase}")

"""
