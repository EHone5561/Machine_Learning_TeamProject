# ALICE M1 — final balanced demo

Real/Sim trajectory classification and task-relative quality scoring. See [FINAL_CHANGES.md](FINAL_CHANGES.md) for modification locations, validation, ceiling rationale, and limitations.

## Demo
```powershell
uv sync --locked --python 3.14
uv run --locked jupyter lab
```
Open `04_Inference.ipynb`, edit `DATA_PATH`, Run All. Optional label CSV or exact success/fail folders enable evaluation after inference; no labels required.

CLI alternative:
```powershell
uv run --locked python src/demo_cli.py "PATH_TO_DATA" --output results/runs/demo/predictions.csv
```

- `01_Pipeline.ipynb`: method and inference
- `02_Inspection.ipynb`: evidence and historical exploratory figures
- `03_Dataset_Conversion.ipynb`: convert to 2nd schema
- `04_Inference.ipynb`: final demo
- `refit_balanced.py`: exact-split audit and checkpoint refit (checkpoint already provided)
- `results/balanced/metrics.csv`: final development OOF; historical results elsewhere are not final-model metrics.

Block OOF BA 74.52%, AUROC 0.8298; stratified 5-fold BA 74.81%, AUROC 0.8264. Independent test performance unknown. Clustering retained for historical inspection only.
