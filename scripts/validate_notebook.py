"""Validate the Colab notebook JSON structure."""

import json
from pathlib import Path

nb = json.loads(Path(r"E:\cellgemma-plus\notebooks\cellgemma_pillar8192_colab.ipynb").read_text())
print("notebook valid, cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    print(f"cell {i} ({c['cell_type']}): {len(src)} chars")
    if c["cell_type"] == "code":
        compile(src.replace("%cd", "# %cd").replace("!python", "# !python"), f"cell{i}", "exec")
print("code cells compile OK (magics commented)")
