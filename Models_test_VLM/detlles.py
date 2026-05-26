from pathlib import Path
from collections import Counter

FOLDER = Path("/data/VLM/Test_VLMs_FruVer/Models_test_VLM/test_Test_6000")  # cambia esto

counts = Counter()

for file in FOLDER.glob("*.txt"):
    # test_sample_123_25.txt → label = 25
    label = int(file.stem.split("_")[-1])
    counts[label] += 1

print("\nDistribución por clase:\n")

for i in range(3):
    print(f"Clase {i:2d}: {counts[i]}")

print("\nTotal archivos:", sum(counts.values()))
