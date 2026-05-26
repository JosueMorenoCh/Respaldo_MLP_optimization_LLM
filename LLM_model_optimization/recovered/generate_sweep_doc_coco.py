DIM = 1024

header = """program: /data/VLM/Test_VLMs_FruVer/LLM_model_optimization/train_mlp_1.py
method: bayes
entity: josue-moreno-espol
project: LLM_model_optimization_sonar

metric:
  name: val_acc
  goal: maximize

parameters:
"""

command_block = """
command:
  - python
  - ${program}
  - ${args}
"""


with open("/data/VLM/Test_VLMs_FruVer/LLM_model_optimization/sweep_train_llm.yaml", "w") as f:
    f.write(header)

    for i in range(1, DIM + 1):
        f.write(f"""  x_{i}:
    distribution: uniform
    min: -3
    max: 3

""")

    f.write(command_block)

print("sweep.yaml generado hasta x_1024")

