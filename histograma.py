import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------
# 1. Cargar CSV
# ---------------------------------------------------
csv_path = Path("/data/VLM/Test_VLMs_FruVer/inference_times.csv")
df = pd.read_csv(csv_path)

# Verifica columnas
print("Columnas:", df.columns.tolist())

# ---------------------------------------------------
# 2. Extraer columna inference_ms
# ---------------------------------------------------
times = df["inference_ms"]

print(f"Total muestras: {len(times)}")
print(f"Promedio: {times.mean():.3f} ms")
print(f"Mediana: {times.median():.3f} ms")

# ---------------------------------------------------
# 3. Graficar histograma y guardarlo
# ---------------------------------------------------
output_dir = Path("/data/VLM/Test_VLMs_FruVer")
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "hist_inference_ms.png"

plt.figure(figsize=(10, 6))
plt.hist(times, bins=20)
plt.xlabel("Inference time (ms)")
plt.ylabel("Frequency")
plt.title("Histograma de inference_ms")
plt.grid(True)

# Guardar figura
plt.savefig(output_file, dpi=300)
plt.show()

print(f"Histograma guardado en: {output_file}")
