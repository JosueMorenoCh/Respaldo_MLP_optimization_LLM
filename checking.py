import pandas as pd
from pathlib import Path

# -----------------------------------------
# CONFIGURACIÓN
# -----------------------------------------

csv_path = "/data/VLM/Test_VLMs_FruVer/code_descr(fruver48).csv"   # CSV con CÓDIGO,DESCRIPCIÓN
root_folder = Path("/data/VLM/Test_VLMs_FruVer/images/Dataset")    # Carpeta que contiene carpetas por código

# -----------------------------------------
# LEER CSV Y OBTENER LISTA DE CÓDIGOS
# -----------------------------------------

df = pd.read_csv(csv_path)

# Asegurar que los códigos se leen como strings
df["CÓDIGO"] = df["CÓDIGO"].astype(str)

# Crear un diccionario: código → descripción
code_to_descr = dict(zip(df["CÓDIGO"], df["DESCRIPCIÓN"]))

csv_codes = set(code_to_descr.keys())
print(f"Códigos en CSV: {len(csv_codes)}")

# -----------------------------------------
# LEER CARPETAS EXISTENTES EN EL DIRECTORIO
# -----------------------------------------

folder_codes = {folder.name for folder in root_folder.iterdir() if folder.is_dir()}
print(f"Carpetas encontradas: {len(folder_codes)}")

# -----------------------------------------
# COMPARAR
# -----------------------------------------

faltantes = csv_codes - folder_codes        # Están en CSV pero NO en carpetas
sobrantes = folder_codes - csv_codes        # Hay carpeta pero no está en CSV
coinciden = csv_codes & folder_codes        # Están tanto en CSV como en carpetas

# -----------------------------------------
# RESULTADOS
# -----------------------------------------

print("\n===== FALTAN (código + descripción, está en CSV pero no hay carpeta) =====")
if not faltantes:
    print("✔ No falta ninguna carpeta.")
else:
    for code in sorted(faltantes):
        print(f"{code}  -->  {code_to_descr.get(code, '(sin descripción)')}")

print("\n===== SOBRAN (carpetas sin código en CSV) =====")
if not sobrantes:
    print("✔ No hay carpetas sobrantes.")
else:
    for code in sorted(sobrantes):
        print(f"{code}  -->  (carpeta sin código en CSV)")

print("\n===== COINCIDEN (código + descripción presentes en CSV y carpetas) =====")
if not coinciden:
    print("⚠ No hay coincidencias (¡algo está muy mal!).")
else:
    for code in sorted(coinciden):
        print(f"{code}  -->  {code_to_descr.get(code)}")

print("\nHecho.")