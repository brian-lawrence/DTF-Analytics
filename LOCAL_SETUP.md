# DTF Analytics — local dashboard integration

This code-only package is designed around the finalized notebook's Cell 272
dashboard exports and Cell 273 metadata. It does not contain tracking data,
predictions, model binaries or the original notebook.

## Public demonstration (fresh clone)

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

No private artifacts are needed for the public mode. It contains transcribed research aggregates and a synthetic interactive example. Full research mode becomes available when the authorized exports are present. A clean clone does not automatically reproduce fitted models.

## Windows setup

Extract the contents (not an extra enclosing folder) into your already-created
`DTF-Analytics` repository. Preserve your existing `artifacts`, `data`,
`notebooks`, `.venv`, and `.git`.

Expected structure:

```
DTF-Analytics/
  app.py
  requirements-dashboard.txt
  .streamlit/config.toml
  src/
  scripts/
  tests/
  notebooks/research.ipynb
  artifacts/final_research/
    RESEARCH_COMPLETE.json
    dashboard_checksums.csv
    dashboard_data/
      *.parquet
      threat_surfaces/
      tracking/
```

From PowerShell in the repository root:

```powershell
& .\.venv\Scripts\python.exe scripts\verify_artifacts.py
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

Stop the server by pressing Ctrl+C. If a dashboard dependency is missing:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

To use exports at a different location, set the environment variable
`DTF_RESEARCH_DIR` to the local final_research directory before launch.

Optional personalization maps: copy only
`personalized_xt_surfaces.parquet` from the Drive folder
`AnalyticsCup_Outputs/player_specific_threat/` to
`artifacts/player_specific_threat/`. The personalized metrics view works
without that additional file.

## What it includes

- A read-only dashboard over the original 16 tables.
- Fold-specific xT maps and paired offensive/defense-aware destination maps.
- Separate personalization, action-disruption and shot-quality views.
- Coverage-first defender profiles and exact-frame tactical snapshots.
- Model performance, metric definitions and limitations.
- An artifact/schema/checksum verification script and thirteen numerical unit tests.
- A notebook sanitization helper (not run automatically).

The dashboard never retrains a model. The research notebook is the original
training workflow; this package does not yet refactor or independently
reproduce its entire training process. Unit tests use synthetic mathematical
fixtures. Full app runtime and artifact validation must be performed against
your local exported files.

## Publication

The research artifacts, raw data and trained model files are private local
dependencies and should remain excluded from Git. Do not publish the source
notebook with embedded outputs. The optional helper
`scripts/prepare_public_notebook.py` makes an output-free copy, but code and
markdown must still be reviewed for private paths, inline records, secrets and
competition redistribution rules. This is not a complete submission package yet.

Interpretation: DTF, PDTF, PSA, action metrics and SQS are model-based descriptive
comparisons, not causal points saved. Personalization uses full-season
aggregates, and data selection differs by task. Game-bootstrap intervals are
conditional on the fitted models and only ten tracking games.
