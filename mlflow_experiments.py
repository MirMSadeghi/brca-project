# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anndata>=0.14.0",
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "mlflow==3.18.1",
#     "numpy>=2.5.5",
#     "pandas>=3.1.2",
#     "scikit-learn>=1.9.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tracking the PAM50 experiments with MLflow

    Every time we train a model we get a handful of numbers (accuracy, macro F1, ...) and a few pictures (the confusion matrix). Once we compare several gene sets and several models, writing these down by hand gets messy. **MLflow** keeps this lab notebook for us.

    The words MLflow uses:
    - **Run**: one training of one model on one gene set, for example "logistic regression on limma50".
    - **Parameters** (params): the settings we chose *before* training: gene set, number of genes, model, `C`, `class_weight`, ...
    - **Metrics**: the numbers we measured *after* training: accuracy, balanced accuracy, macro F1, ...
    - **Artifacts**: files saved with the run: the confusion matrix picture, the cross-validation table, the gene list and the trained model.
    - **Experiment**: a folder of related runs. Every run from this notebook goes into the experiment `pam50-subtypes`.

    Where it is all stored (no account, nothing leaves your Mac):
    - `mlflow.db`: a small SQLite database file with the runs, params and metrics.
    - `mlartifacts/`: a normal folder with the artifact files.

    This notebook trains every chosen model on every chosen limma gene set, scores it the same way as `LR-model.py`, and logs it. To look at the results, open the MLflow UI (last section).
    """)
    return


@app.cell
def _():
    import marimo as mo
    import itertools
    import logging
    import time
    from pathlib import Path

    import anndata as ad
    import matplotlib.pyplot as plt
    import mlflow
    import numpy as np
    import pandas as pd
    from sklearn import metrics
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    PROJECT_ROOT = "/Users/mahdyar/uniproject/uniproject-code"
    DATA_FILE = PROJECT_ROOT + "/Processed/tcga_brca.h5ad"
    LIMMA_GENES_FILE = PROJECT_ROOT + "/Processed/limma_genes.csv"

    # the order we show the subtypes in, in every table and plot
    SUBTYPE_ORDER = ["Luminal A", "Luminal B", "HER2-enriched", "Basal-like", "Normal-like"]
    # short names for metric names such as test_f1_LumA (same as feature_selection.py)
    SHORT_SUBTYPE_NAMES = {
        "Luminal A": "LumA",
        "Luminal B": "LumB",
        "HER2-enriched": "Her2",
        "Basal-like": "Basal",
        "Normal-like": "Normal",
    }
    return (
        DATA_FILE,
        DummyClassifier,
        GridSearchCV,
        LIMMA_GENES_FILE,
        LogisticRegression,
        PROJECT_ROOT,
        Path,
        SHORT_SUBTYPE_NAMES,
        SUBTYPE_ORDER,
        StandardScaler,
        StratifiedKFold,
        ad,
        itertools,
        logging,
        make_pipeline,
        metrics,
        mlflow,
        mo,
        np,
        pd,
        plt,
        time,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Point MLflow at the project's tracking store

    - The **tracking URI** tells MLflow where to write runs, params and metrics. `sqlite:///` followed by a path means "a SQLite database file at this path". We give the full path, so it always finds the project's `mlflow.db`, wherever the notebook is started from.
    - The **experiment** groups our runs. We create it once, and every later run is added to it.
    - Each experiment remembers its own **artifact folder**. Ours is the plain folder `mlartifacts/pam50-subtypes/`, so logging works whether or not the MLflow UI is open. (The `Default` experiment in `mlflow.db` was made by `mlflow server`, and its artifacts only work while that server runs, so we don't use it.)
    """)
    return


@app.cell
def _(PROJECT_ROOT, Path, mlflow, mo):
    MLFLOW_TRACKING_URI = "sqlite:///" + PROJECT_ROOT + "/mlflow.db"
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    EXPERIMENT_NAME = "pam50-subtypes"
    # as_uri() writes the folder path in the file:///Users/... form MLflow expects
    EXPERIMENT_ARTIFACTS = Path(PROJECT_ROOT, "mlartifacts", EXPERIMENT_NAME).as_uri()

    # create the experiment only the first time; after that we reuse it
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=EXPERIMENT_ARTIFACTS)

    # every run started from now on is filed under this experiment
    mlflow_experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    mo.md(
        f"Logging to experiment **{mlflow_experiment.name}** "
        f"(id {mlflow_experiment.experiment_id}) in `{MLFLOW_TRACKING_URI}`"
    )
    return (mlflow_experiment,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Rebuild the train/test split

    limma chose its genes using only the training patients, so we must use **exactly the same split** as `feature_selection.py`: same cohort filter, same `test_size`, same `stratify` and same `random_state`. If we split differently, some test patients would have helped choose the genes, and the test score would look better than it really is (**data leakage**).
    """)
    return


@app.cell
def _(DATA_FILE, ad, mo, train_test_split):
    adata = ad.read_h5ad(DATA_FILE)

    # same cohort as feature_selection.py: tumour samples that have a PAM50 label
    cohort_adata = adata[(adata.obs["pam50"].notnull()) & (adata.obs["tissue_type"] == "Tumor")]

    # same split as feature_selection.py (copy these arguments exactly)
    train_ids, test_ids = train_test_split(
        # .to_numpy() turns the sample names into a plain NumPy array: with pandas 3
        # + pyarrow, obs_names is an Arrow-backed string Index that train_test_split
        # cannot pick rows out of by integer position (it crashes with a TypeError)
        cohort_adata.obs_names.to_numpy(),
        test_size=0.2,
        stratify=cohort_adata.obs["pam50"],
        random_state=42,
    )
    train_adata = cohort_adata[train_ids].copy()
    test_adata = cohort_adata[test_ids].copy()

    # the answers we want to predict, as plain strings (pam50 is stored as a Categorical)
    y_train = train_adata.obs["pam50"].astype(str)
    y_test = test_adata.obs["pam50"].astype(str)

    mo.md(f"**{train_adata.n_obs}** training patients and **{test_adata.n_obs}** test patients")
    return test_adata, train_adata, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Load the limma gene sets

    `Processed/limma_genes.csv` (written by `feature_selection.py`) has one row per gene and a `True`/`False` column for each gene set: `limma10`, `limma20`, ... Each model is fed the **log2(TPM + 1)** expression of the genes in one set, the same values limma used.
    """)
    return


@app.cell
def _(LIMMA_GENES_FILE, np, pd):
    limma_genes = pd.read_csv(LIMMA_GENES_FILE)

    # the gene-set columns are the ones named limma10, limma20, ...
    gene_set_names = [_column for _column in limma_genes.columns if _column.startswith("limma")]


    def gene_ids_for(gene_set):
        """The Ensembl IDs of the genes in one gene set (they match adata.var_names)."""
        return limma_genes.loc[limma_genes[gene_set], "gene_id"].tolist()


    def log_expression(adata_subset, gene_ids):
        """log2(TPM + 1) of the chosen genes: samples are rows, genes are columns."""
        return pd.DataFrame(
            np.log2(adata_subset[:, gene_ids].layers["tpm"] + 1),
            index=adata_subset.obs_names,
            columns=gene_ids,
        )


    pd.Series({_name: len(gene_ids_for(_name)) for _name in gene_set_names}, name="genes in set")
    return gene_ids_for, gene_set_names, limma_genes, log_expression


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The models

    Each model is a scikit-learn **pipeline** plus a **grid** of hyperparameter values to try with cross-validation:

    - **`majority_baseline`** always predicts the most common subtype in the training set (Luminal A). It learns nothing from the genes, so it shows the score any real model has to beat. Its accuracy looks decent only because the classes are unbalanced; its macro F1 shows how bad it really is.
    - **`logistic_regression`** is the model from `LR-model.py`: `StandardScaler` then L2-penalised logistic regression with `class_weight="balanced"`, and `C` chosen from the same 6 values.

    **To add a model later** (an SVM or a random forest, for example), add one entry to `MODEL_SPECS`. The rest of the notebook, the MLflow logging included, picks it up automatically.
    """)
    return


@app.cell
def _(DummyClassifier, LogisticRegression, StandardScaler, make_pipeline):
    MODEL_SPECS = {
        "majority_baseline": {
            "pipeline": make_pipeline(DummyClassifier(strategy="most_frequent")),
            "param_grid": {},  # nothing to tune
        },
        "logistic_regression": {
            "pipeline": make_pipeline(
                StandardScaler(),  # mean 0, standard deviation 1 for every gene, learned on training data only
                LogisticRegression(
                    class_weight="balanced",  # rare subtypes count more during training
                    max_iter=5000,  # enough steps for the solver to converge
                    random_state=42,
                ),
            ),
            # "logisticregression__C" means: the C of the pipeline step named logisticregression
            "param_grid": {"logisticregression__C": [0.0001, 0.001, 0.01, 0.1, 1, 10]},
        },
    }
    return (MODEL_SPECS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Train and score one run

    `train_and_score(gene_set, model_name)` does one whole experiment and returns everything we want to log. It doesn't talk to MLflow at all; that is the next section's job.

    1. Build `X_train` and `X_test` from the genes in the set.
    2. **Choose the hyperparameters with 5-fold cross-validation on the training set only** (`GridSearchCV`, scored by macro F1). It then refits the best pipeline on the whole training set.
    3. **Use the test set once**, with that final model.

    A note on honesty: the genes were picked by limma on the *whole* training set, so the validation folds inside cross-validation already helped choose them. The cross-validated scores are therefore a little optimistic. The **test** score is the honest one, because the test patients played no part in choosing the genes, the scaling, `C` or the weights.
    """)
    return


@app.cell
def _(
    GridSearchCV,
    MODEL_SPECS,
    SHORT_SUBTYPE_NAMES,
    SUBTYPE_ORDER,
    StratifiedKFold,
    gene_ids_for,
    limma_genes,
    log_expression,
    metrics,
    pd,
    plt,
    test_adata,
    time,
    train_adata,
    y_test,
    y_train,
):
    # 5 folds that keep the subtype proportions; same folds as LR-model.py
    CV_FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # macro F1 = the mean F1 over the 5 subtypes, so small subtypes count as much as big ones.
    # zero_division=0 scores a subtype that is never predicted as F1 = 0 instead of printing a
    # warning (the majority baseline only ever predicts Luminal A).
    MACRO_F1_SCORER = metrics.make_scorer(metrics.f1_score, average="macro", zero_division=0)


    def score_predictions(y_true, y_pred):
        """The headline numbers for one set of predictions."""
        return {
            "accuracy": metrics.accuracy_score(y_true, y_pred),
            "balanced_accuracy": metrics.balanced_accuracy_score(y_true, y_pred),
            "macro_f1": metrics.f1_score(y_true, y_pred, average="macro", zero_division=0),
        }


    def confusion_figure(y_true, y_pred, title):
        """Counts on the left; on the right each row divided by its total (the recall of each subtype)."""
        figure, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, normalize, panel_title, number_format in [
            (axes[0], None, "Counts", "d"),
            (axes[1], "true", "Share of each true subtype (recall)", ".2f"),
        ]:
            metrics.ConfusionMatrixDisplay.from_predictions(
                y_true, y_pred, labels=SUBTYPE_ORDER, normalize=normalize,
                values_format=number_format, cmap="Blues", colorbar=False, ax=ax,
            )
            ax.set_title(panel_title)
            ax.tick_params(axis="x", labelrotation=30)
        figure.suptitle(title)
        figure.tight_layout()
        return figure


    def train_and_score(gene_set, model_name):
        """Tune, train and test one model on one gene set. Returns everything we want to log."""
        spec = MODEL_SPECS[model_name]
        gene_ids = gene_ids_for(gene_set)
        X_train = log_expression(train_adata, gene_ids)
        X_test = log_expression(test_adata, gene_ids)

        # step 2: cross-validated search on the training set, then refit on all of it
        search = GridSearchCV(
            spec["pipeline"],
            spec["param_grid"],
            scoring=MACRO_F1_SCORER,
            cv=CV_FOLDS,
            n_jobs=-1,  # use every CPU core
            return_train_score=True,  # also score the training part of each fold, to spot overfitting
        )
        start = time.perf_counter()
        search.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start

        # step 3: the test set, used once
        test_predictions = search.predict(X_test)
        train_scores = score_predictions(y_train, search.predict(X_train))
        test_scores = score_predictions(y_test, test_predictions)
        per_subtype_f1 = metrics.f1_score(
            y_test, test_predictions, labels=SUBTYPE_ORDER, average=None, zero_division=0
        )

        # the row of the cross-validation table for the hyperparameters that won
        cv_results = pd.DataFrame(search.cv_results_)
        best_cv_row = cv_results.loc[search.best_index_]
        # the classifier at the end of the refitted pipeline, holding the winning hyperparameters
        final_classifier = search.best_estimator_[-1]

        params = {
            "gene_set": gene_set,
            "n_genes": len(gene_ids),
            "model": model_name,
            "pipeline_steps": " -> ".join(search.best_estimator_.named_steps),
            "param_grid": str(spec["param_grid"]),
            "cv_folds": CV_FOLDS.get_n_splits(),
            "cv_scoring": "macro F1",
            "expression": "log2(TPM + 1)",
            "split_test_size": 0.2,
            "split_random_state": 42,
            "n_train": len(y_train),
            "n_test": len(y_test),
            # every setting of the classifier (C, class_weight, max_iter, ...), with the best C filled in
            **final_classifier.get_params(),
        }
        metric_values = {
            "cv_macro_f1_mean": best_cv_row["mean_test_score"],
            "cv_macro_f1_std": best_cv_row["std_test_score"],
            "cv_train_macro_f1_mean": best_cv_row["mean_train_score"],
            **{f"train_{_name}": _value for _name, _value in train_scores.items()},
            **{f"test_{_name}": _value for _name, _value in test_scores.items()},
            **{
                f"test_f1_{SHORT_SUBTYPE_NAMES[_subtype]}": _value
                for _subtype, _value in zip(SUBTYPE_ORDER, per_subtype_f1)
            },
            "fit_seconds": fit_seconds,
        }

        confusion_counts = pd.DataFrame(
            metrics.confusion_matrix(y_test, test_predictions, labels=SUBTYPE_ORDER),
            index=pd.Index(SUBTYPE_ORDER, name="true subtype"),
            columns=pd.Index(SUBTYPE_ORDER, name="predicted subtype"),
        )
        test_report = pd.DataFrame(
            metrics.classification_report(
                y_test, test_predictions, labels=SUBTYPE_ORDER, output_dict=True, zero_division=0
            )
        ).T

        return {
            "params": params,
            "metrics": metric_values,
            "model": search.best_estimator_,
            "input_example": X_train.head(3),  # a few rows, so MLflow can record the model's input columns
            "confusion_figure": confusion_figure(
                y_test, test_predictions, f"{model_name} on {gene_set} (test set)"
            ),
            "confusion_counts": confusion_counts,
            "test_report": test_report,
            "cv_results": cv_results,
            "genes": limma_genes.loc[limma_genes["gene_id"].isin(gene_ids), ["gene_id", "gene_name"]],
        }

    return (train_and_score,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Log one run to MLflow

    `log_to_mlflow(result)` writes one result from `train_and_score` as one MLflow run:

    - `mlflow.start_run()` opens a run. Everything logged inside the `with` block belongs to it. When the block ends the run is marked FINISHED (or FAILED if an error happened).
    - `log_params` and `log_metrics` save the dictionaries of settings and scores.
    - `set_tags` adds free-form labels, handy for filtering in the UI.
    - `log_figure` and `log_text` save files (artifacts): the confusion matrix picture and CSV tables.
    - `mlflow.sklearn.log_model` saves the trained pipeline, so it can be loaded again later with `mlflow.sklearn.load_model`.

    We log by hand instead of using `mlflow.sklearn.autolog()`: autolog only sees `fit`, so it records training scores but never the test scores we care about.
    """)
    return


@app.cell
def _(logging, mlflow):
    # With each saved model MLflow writes a small file listing the packages it needs, and it
    # warns that it can't find `pip` (marimo's sandbox installs packages with uv, not pip).
    # The model is saved fine, so we hide that one warning.
    logging.getLogger("mlflow.utils.environment").setLevel(logging.ERROR)


    def log_to_mlflow(result):
        """Write one result from train_and_score to MLflow as one run. Returns the run's id."""
        run_name = f"{result['params']['model']}-{result['params']['gene_set']}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(result["params"])
            mlflow.log_metrics(result["metrics"])
            mlflow.set_tags({"notebook": "mlflow_experiments.py", "target": "pam50"})

            mlflow.log_figure(result["confusion_figure"], "confusion_matrix.png")
            mlflow.log_text(result["confusion_counts"].to_csv(), "confusion_matrix.csv")
            mlflow.log_text(result["test_report"].to_csv(), "classification_report.csv")
            mlflow.log_text(result["cv_results"].to_csv(index=False), "cv_results.csv")
            mlflow.log_text(result["genes"].to_csv(index=False), "genes.csv")

            mlflow.sklearn.log_model(
                result["model"], name="model", input_example=result["input_example"]
            )
        return run.info.run_id

    return (log_to_mlflow,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Choose what to run, then press the button

    marimo runs every cell when the notebook opens. Training and logging only happen when you **press the button**, so just opening the notebook doesn't add a second copy of every run. Each press logs a new set of runs. (If the file is run as a script, `uv run mlflow_experiments.py`, there is no button, so everything selected is logged straight away.)
    """)
    return


@app.cell
def _(MODEL_SPECS, gene_set_names, mo):
    gene_set_selector = mo.ui.multiselect(options=gene_set_names, value=gene_set_names, label="Gene sets")
    model_selector = mo.ui.multiselect(options=list(MODEL_SPECS), value=list(MODEL_SPECS), label="Models")
    log_button = mo.ui.run_button(label="Train, test and log to MLflow")
    mo.vstack([gene_set_selector, model_selector, log_button])
    return gene_set_selector, log_button, model_selector


@app.cell
def _(
    gene_set_selector,
    itertools,
    log_button,
    log_to_mlflow,
    mo,
    model_selector,
    pd,
    plt,
    train_and_score,
):
    run_requested = log_button.value or mo.app_meta().mode == "script"

    logged_runs = []
    if run_requested:
        # every combination of the chosen gene sets and models
        _jobs = list(itertools.product(gene_set_selector.value, model_selector.value))
        for _gene_set, _model_name in mo.status.progress_bar(_jobs, title="Training and logging"):
            _result = train_and_score(_gene_set, _model_name)
            _run_id = log_to_mlflow(_result)
            plt.close(_result["confusion_figure"])  # the picture is saved in MLflow; free its memory
            logged_runs.append({
                "gene set": _gene_set,
                "model": _model_name,
                "test macro F1": round(_result["metrics"]["test_macro_f1"], 3),
                "run id": _run_id,
            })
    logged_runs_table = pd.DataFrame(logged_runs)

    if run_requested:
        _message = mo.vstack([mo.md(f"Logged **{len(logged_runs_table)}** runs to MLflow."), logged_runs_table])
    else:
        _message = mo.md("Nothing logged yet in this session. Press the button to train and log the selected runs.")
    _message
    return (logged_runs_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Read the results back from MLflow

    `mlflow.search_runs` returns the experiment's runs as a pandas table, with columns such as `params.gene_set` and `metrics.test_macro_f1`. If a combination was logged more than once, we keep only its newest run. This cell runs again by itself after you press the button.
    """)
    return


@app.cell
def _(logged_runs_table, mlflow, mlflow_experiment, mo, pd):
    # newest runs first, so drop_duplicates below keeps the newest run of each combination
    mlflow_runs = mlflow.search_runs(
        experiment_ids=[mlflow_experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
    )

    _columns = {
        "params.gene_set": "gene set",
        "params.n_genes": "genes",
        "params.model": "model",
        "params.C": "C",
        "metrics.cv_macro_f1_mean": "CV macro F1",
        "metrics.cv_macro_f1_std": "CV std",
        "metrics.train_macro_f1": "train macro F1",
        "metrics.test_accuracy": "test accuracy",
        "metrics.test_balanced_accuracy": "test balanced acc.",
        "metrics.test_macro_f1": "test macro F1",
    }
    if mlflow_runs.empty:
        latest_results = pd.DataFrame()
        _output = mo.md("The experiment has no runs yet.")
    else:
        latest_results = (
            mlflow_runs.drop_duplicates(subset=["params.gene_set", "params.model"])
            .reindex(columns=list(_columns))  # a column that doesn't exist yet is left empty
            .rename(columns=_columns)
            .astype({"genes": int})
            .sort_values(["model", "genes"])
            .round(3)
            .reset_index(drop=True)
        )
        # one row per gene set, one column per model: the test macro F1 at a glance
        test_f1_by_model = latest_results.pivot(index="gene set", columns="model", values="test macro F1")
        test_f1_by_model = test_f1_by_model.loc[
            latest_results.drop_duplicates("gene set").sort_values("genes")["gene set"]
        ]
        _output = mo.vstack([
            mo.md(
                f"**{len(mlflow_runs)}** runs in `{mlflow_experiment.name}` "
                f"({len(logged_runs_table)} logged in this session). Newest run of each combination:"
            ),
            latest_results,
            mo.md("**Test macro F1** by gene set and model:"),
            test_f1_by_model,
        ])
    _output
    return (latest_results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Open the MLflow UI

    In a terminal:

    ```bash
    cd /Users/mahdyar/uniproject/uniproject-code
    .conda/bin/mlflow ui --port 5001
    ```

    then open **http://127.0.0.1:5001** in the browser. Leave the terminal open while you use the UI, and press `Ctrl+C` there to stop it. (If the conda environment is active, plain `mlflow ui --port 5001` works too.)

    - **Why `cd` first:** `mlflow ui` reads the `mlflow.db` in the folder it is started from. Started anywhere else, it makes a new, empty `mlflow.db` there and shows no runs.
    - **Why port 5001 and 127.0.0.1:** on macOS the AirPlay Receiver already uses port 5000, and `http://localhost:5000` can reach it instead of MLflow, which shows a "403 Forbidden" page.

    What to look at in the UI:
    - MLflow 3 opens in its **GenAI** view (traces, prompts, judges), which is for chatbots and has nothing to do with us. Click **Model training** at the top left to get the view for classic models like ours.
    - **Experiments → pam50-subtypes**: one row per run. Use **Columns** to show metrics such as `test_macro_f1`, and click a column header to sort.
    - Tick a few runs and click **Compare**: their params and metrics side by side, plus charts (for example `test_macro_f1` against `n_genes`).
    - Click a run, then **Artifacts**: the confusion matrix, the cross-validation table, the gene list and the saved model.
    """)
    return


if __name__ == "__main__":
    app.run()
