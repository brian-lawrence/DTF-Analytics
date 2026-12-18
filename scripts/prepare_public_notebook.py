"""Create a source-only copy; do not edit the private research notebook."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
source=root/"notebooks"/"research.ipynb"
target=root/"notebooks"/"research_public.ipynb"
nb=json.loads(source.read_text(encoding="utf-8"))
for c in nb["cells"]:
    if c["cell_type"]=="code":
        c["outputs"]=[]
        c["execution_count"]=None
    c["metadata"]={}
    if "attachments" in c: del c["attachments"]
nb["metadata"]={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}}
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")
print(f"Created {target.name}. Review code literals, paths, and competition data rules before publishing.")
