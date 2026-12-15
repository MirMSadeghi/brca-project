# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anndata>=0.14.0",
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "pandas>=3.1.2",
#     "scikit-learn>=1.9.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import anndata as ad
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn import metrics


    PROJECT_ROOT = "/Users/mahdyar/uniproject/uniproject-code"
    DATA_FILE = PROJECT_ROOT + "/Processed/tcga_brca.h5ad"
    return (
        DATA_FILE,
        GridSearchCV,
        LogisticRegression,
        PROJECT_ROOT,
        StandardScaler,
        StratifiedKFold,
        ad,
        make_pipeline,
        metrics,
        mo,
        np,
        pd,
        plt,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Load genes from feature-selection results
    """)
    return


@app.cell
def _(DATA_FILE, PROJECT_ROOT, ad, pd, train_test_split):


    adata = ad.read_h5ad(DATA_FILE)

    # load same split as in feature_selection.py
    cohort_adata = adata[(adata.obs["pam50"].notnull()) & (adata.obs["tissue_type"] == "Tumor")]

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


    # load selected genes from feature_selection.py
    LIMMA_GENES_FILE = PROJECT_ROOT + "/Processed/limma_genes.csv"
    limma_genes = pd.read_csv(LIMMA_GENES_FILE)

    selected_genes = limma_genes.loc[limma_genes["limma50"], ["gene_id", "gene_name"]]

    selected_gene_ids = selected_genes["gene_id"].tolist()

    selected_genes
    return selected_gene_ids, test_adata, train_adata


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Get log2tpm values for the selected genes
    """)
    return


@app.cell
def _(np, pd, selected_gene_ids, test_adata, train_adata):
    # get log2(TPM+1) expression matrix for selected genes in train samples
    sample_df = pd.DataFrame(
            data = np.log2(train_adata[:, selected_gene_ids].layers["tpm"] + 1),
            index = train_adata.obs_names,
            columns = selected_gene_ids
        )
    X_train = sample_df.values
    y_train = train_adata.obs["pam50"].values

    sample_df = pd.DataFrame(
            data = np.log2(test_adata[:, selected_gene_ids].layers["tpm"] + 1),
            index = test_adata.obs_names,
            columns = selected_gene_ids
        )
    X_test = sample_df.values
    y_test = test_adata.obs["pam50"].values
    return X_test, X_train, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Test C hyperparameter values for LR with cross-validation
    """)
    return


@app.cell
def _(
    GridSearchCV,
    LogisticRegression,
    StandardScaler,
    StratifiedKFold,
    X_train,
    make_pipeline,
    y_train,
):

    # c values to search
    c_grid = [0.0001, 0.001, 0.01, 0.1, 1, 10]

    # stratified split
    cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipeline = make_pipeline(
        StandardScaler(),   # we need to scale before running LR
        LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        )
    )


    # cross validated search for hyperparameter C
    grid = GridSearchCV(
        estimator=lr_pipeline,
        param_grid={"logisticregression__C": c_grid},
        scoring="f1_macro", # because of class imbalance
        cv=cv_folds,
        n_jobs=-1,
        return_train_score=True,  # also score each fold training part, to spot overfitting
        )

    grid.fit(X_train, y_train)
    return (grid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Hyperparameter (C) search results
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.1. Grid table
    """)
    return


@app.cell
def _(grid, pd):
    cv_table = pd.DataFrame(grid.cv_results_)[[
        "param_logisticregression__C",
        "mean_train_score",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
    ]].rename(columns={"param_logisticregression__C": "C"})

    cv_table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2. C curve
    """)
    return


@app.cell
def _(grid, plt):
    # the cross-validation curve: mean macro F1 (± 1 standard deviation over the folds) for each C
    _cv = grid.cv_results_
    _C_values = _cv["param_logisticregression__C"].astype(float)
    cv_curve, _ax = plt.subplots(figsize=(6, 3.5))
    _ax.errorbar(_C_values, _cv["mean_test_score"], yerr=_cv["std_test_score"], marker="o", capsize=3)
    _ax.axvline(grid.best_params_["logisticregression__C"], linestyle="--", color="grey")
    _ax.set_xscale("log")
    _ax.set_xlabel("C (larger = weaker penalty)")
    _ax.set_ylabel("cross-validated macro F1")
    _ax.set_title("Choosing C on the training set")
    cv_curve.tight_layout()
    cv_curve
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Test Score
    """)
    return


@app.cell
def _(X_test, X_train, grid, metrics, pd, y_test, y_train):
    test_predictions = grid.predict(X_test)

    def score_predictions(y_true, y_pred):
        return {
            "accuracy": metrics.accuracy_score(y_true, y_pred),
            "balanced accuracy": metrics.balanced_accuracy_score(y_true, y_pred),
            "macro F1": metrics.f1_score(y_true, y_pred, average="macro"),
        }

    lr_scores = pd.DataFrame({
        "train": score_predictions(y_train, grid.predict(X_train)),
        "test": score_predictions(y_test, test_predictions),
    }).round(3)
    lr_scores
    return (test_predictions,)


@app.cell
def _(metrics, plt, test_predictions, y_test):
    confusion_figure, _axes = plt.subplots(1, 2, figsize=(13, 5))
    # normalize=None gives counts; normalize="true" divides each row (true subtype) by its total
    for _ax, _normalize, _title, _format in [
        (_axes[0], None, "Counts", "d"),
        (_axes[1], "true", "Share of each true subtype (recall)", ".2f"),
    ]:
        metrics.ConfusionMatrixDisplay.from_predictions(
            y_test, test_predictions, labels=["Luminal A", "Luminal B", "HER2-enriched", "Basal-like", "Normal-like"], normalize=_normalize,
            values_format=_format, cmap="Blues", colorbar=False, ax=_ax,
        )
        _ax.set_title(_title)
        _ax.tick_params(axis="x", labelrotation=30)
    confusion_figure.tight_layout()
    confusion_figure
    return


if __name__ == "__main__":
    app.run()
