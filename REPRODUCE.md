# Reproducing the analysis

## Original workflow and portable replay

- `notebooks/research_public.ipynb` is the output-stripped historical research notebook. It preserves the actual analytical source, including recovery cells and Colab path assumptions.
- `notebooks/reproduce.ipynb` is a portable adaptation of that notebook, preserving the research procedures and estimator configuration. It removes duplicate/recovery-only diagnostics, validates the tracking archives instead of copying them over existing files, and reuses the verified movement fold assignments. It has been syntax-checked, **not independently executed end-to-end**.

The original research completed, and its exported files were verified after download. The portable replay is intended to help other researchers regenerate the artifacts, not a separate completed replication.

## 1. Data and environment

Obtain the authorized SkillCorner 2025–26 basketball competition dataset from the organizers. Keep it local and never commit it to this repository. The input directory must contain the ten games' metadata, dynamic events and genuine gzip-compressed XY tracking files, shooting/drive/pick aggregates and the player alias CSV. Git LFS pointer files cannot be used as tracking files.

Prefer Python 3.13 for the research environment. The research package versions below were recorded in the original run. Seaborn and Jupyter are additional notebook dependencies whose exact versions were not recorded.

```bash
python -m pip install -r requirements-research.txt
```

Use a separate environment from the dashboard if dependency versions differ.

## 2. Configure and execute

The easiest command-line entry point (after installation):

```bash
python scripts/reproduce.py --data-dir /path/to/authorized-dataset
```

Use a fresh `--output-dir` on repeat runs. This invokes the same portable notebook and saves an executed private notebook for inspection, including on failure. It must not be committed. The runner and replay have not been independently run end-to-end. For stepwise debugging, use the interactive notebook procedure below.

The portable replay has default paths under the repo: `data/opendata-basketball-main` for input and `artifacts/reproduced` for output. Override these before starting Jupyter.

Windows PowerShell:

```powershell
$env:DTF_DATA_DIR = "C:\path\to\authorized\opendata-basketball-main"
$env:DTF_OUTPUT_DIR = "$PWD\artifacts\reproduced"
python -m jupyter lab
```

Linux/macOS:

```bash
export DTF_DATA_DIR=/path/to/authorized/opendata-basketball-main
export DTF_OUTPUT_DIR="$PWD/artifacts/reproduced"
python -m jupyter lab
```

For Colab, mount your Drive yourself and set the two environment variables in a cell preceding the portable replay configuration. Ensure the research dependencies are installed and restart the runtime if necessary.

Open `notebooks/reproduce.ipynb`. Run from the first cell in order; do not resume with an empty kernel at an arbitrary training cell. The pipeline includes tracking synchronization, ESV, temporal xT, movement and destination models, game-specific fold isolation, personalization, pressure adjustment, action classification, SQS and export validation. Model training can take hours and needs substantial RAM and disk space. Exact timing depends on hardware.

A successful run writes a new `final_research` folder including a completion marker, 16 dashboard tables, 20 held-out fold threat surfaces, tracking exports, evaluation fold manifest, checksums and environment metadata. It does not modify the existing verified `artifacts/final_research` when using the default replay location.

## 3. Run the dashboard against regenerated outputs

In the dashboard environment:

```powershell
$env:DTF_RESEARCH_DIR = "$PWD\artifacts\reproduced\final_research"
python -m pip install -r requirements-dashboard.txt
python scripts\verify_artifacts.py
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

On Linux/macOS: set `export DTF_RESEARCH_DIR="$PWD/artifacts/reproduced/final_research"` instead and use `scripts/verify_artifacts.py`.

To work with the already-generated original artifacts on the author's machine, leave `DTF_RESEARCH_DIR` unset and follow LOCAL_SETUP.md. The verifier checks expected counts, deterministic identities, prediction normalization, game grouping, file hashes and threat-grid availability.

## 4. Evaluation and integrity

The raw research notebook and exports were used to obtain the reported results. Fresh training under a different package environment may change fitted values and expected counts. The replay's integrity assertions intentionally surface such differences rather than silently substituting estimates. If any fail, preserve the error and inspect the original source and data versions before proceeding.

No private artifact, raw tracking file, serialized model, or model-derived row-level dataset is distributed with this repository.
