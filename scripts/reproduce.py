"""Execute the portable notebook using your privately supplied dataset."""
import argparse
import os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True,type=Path)
    p.add_argument("--output-dir",type=Path)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    data=args.data_dir.expanduser().resolve()
    output=(args.output_dir or root/"artifacts"/"reproduced").expanduser().resolve()
    if not data.is_dir():
        p.error("The authorized dataset directory does not exist.")
    if output==data or data in output.parents:
        p.error("Choose an output directory outside the dataset directory.")
    if output.exists() and any(output.iterdir()):
        p.error("Output directory is not empty. Choose a fresh one to avoid overwriting results.")
    output.mkdir(parents=True,exist_ok=True)
    os.environ["DTF_DATA_DIR"]=str(data)
    os.environ["DTF_OUTPUT_DIR"]=str(output)
    # JupyterLab installs these dependencies in the research environment.
    import nbformat
    from nbclient import NotebookClient
    notebook=nbformat.read(root/"notebooks"/"reproduce.ipynb",as_version=4)
    client=NotebookClient(notebook,timeout=None,kernel_name="python3",resources={"metadata":{"path":str(root)}})
    print(f"Running research workflow with private data from {data}. This may take hours.",flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook,output/"executed_research_private.ipynb")
    print(f"Research execution finished. Inspect {output/'final_research'} and run artifact verification.")

if __name__=="__main__": main()
