# 
This undergraduate computer science and bioinformatics project aims to compare machine-learning models on high-dimensional bulk RNA-seq data to predict PAM50 subtypes as well as IDC vs ILC histology.

The raw data has been proccessed into an anndata file available at Proccessed/

This is a learning project so the main goal is for me to learn the ML techniques and algorithms as well as working with the data. So every step and block of code should be commented and explained in a tutorial-like manner.

New notebooks should use marimo and use the marimo's UI tools if possible.

Marimo naming convention: every meaningful variable (tables, masks, subsets, results such as `tumour_obs`, `genes`, `patients`) gets a unique global name so it can be used from any cell; only loop counters and throwaway temporaries (`_i`, `_path`, `_table` inside a loop, `_start` for a timer) start with `_`. Names inside a function body are already local and need no `_`.


Selected genes via feature_selection are in Processed/limma_genes.csv

Experiments are tracked with MLflow (3.18.1, installed in the `.conda` env), stored locally: runs, params and metrics in `mlflow.db` (SQLite), files in `mlartifacts/`. `mlflow_experiments.py` (marimo, PEP 723 sandbox with `mlflow==3.18.1` pinned to match `.conda`, so both agree on the database layout) trains every model in its `MODEL_SPECS` dict on every limmaN gene set and logs each one as a run in the experiment `pam50-subtypes`: params (gene set, N genes, model, classifier settings), metrics (CV/train/test accuracy, balanced accuracy, macro F1, per-subtype test F1), confusion matrix, CV table, gene list and the model. It only logs when its button is pressed (or when run as a script with `uv run mlflow_experiments.py`). New models go into `MODEL_SPECS`. To browse runs: `cd` into this folder, run `.conda/bin/mlflow ui --port 5001`, open http://127.0.0.1:5001 and pick "Model training" at the top left. Avoid `localhost:5000`: macOS AirPlay Receiver owns port 5000 and answers `localhost` with 403 Forbidden.
