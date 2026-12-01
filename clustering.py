# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anndata>=0.13.4",
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "pandas>=3.1.2",
#     "plotly>=7.2.0",
#     "pylimma>=0.3.0",
#     "scikit-learn>=1.9.1",
#     "scipy>=1.18.1",
#     "seaborn>=0.13.2",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import io
    import anndata as ad
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import sklearn as sk
    import pylimma as pl    # python port of limma
    from itertools import combinations
    import plotly.express as px
    from scipy.cluster import hierarchy
    from scipy.spatial.distance import pdist

    return ad, hierarchy, io, mo, np, pd, pdist, plt, sns


@app.cell
def _(ad):
    PROJECT_ROOT = "/Users/mahdyar/uniproject"
    DATA_FILE = PROJECT_ROOT + "/Processed/tcga_brca.h5ad"
    MIN_MEAN_LOG2_TPM = 1.0
    N_TOP_GENES = 2000
    N_CLUSTERS = 5

    adata = ad.read_h5ad(DATA_FILE)
    return MIN_MEAN_LOG2_TPM, N_CLUSTERS, N_TOP_GENES, adata


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data pipeline

    ### Variable Table
    What each variable changes to after each step of the pipeline. This is useful for debugging and understanding the pipeline.

    Read it top to bottom: each row says what is new compared with the row above.
    Shapes are rows × columns, where rows are expression files (samples) and columns are genes.
    Numbers come from a run on 2026-12-01 with `MIN_MEAN_LOG2_TPM = 1.0` and `N_TOP_GENES = 2000`.

    | # | Variable | Kind | Shape | What changed from the previous variable |
    |---|---|---|---|---|
    | 1 | `adata` | AnnData | 1,193 × 60,660 | Starting point, loaded from the `.h5ad`. 1,084 tumour + 109 normal files, every gene. `X` holds raw counts (whole numbers); TPM and FPKM-UQ sit in `layers`. |
    | 2 | `samples` | AnnData (view) | 971 × 60,660 | Only tumour files with a PAM50 subtype are kept: Luminal A 494, Luminal B 197, Basal-like 166, HER2-enriched 78, Normal-like 36. The 109 normal-tissue files and 113 tumours without a PAM50 call are dropped. One file per patient. Genes and values are unchanged. |
    | 3 | `protein_coding_genes` | True/False mask | 60,660 | Not data, just a yes/no per gene: True for the 19,962 genes whose `gene_type` is `protein_coding`. |
    | 4 | `log2_tpm` | DataFrame | 971 × 19,962 | Three changes at once: (a) only protein-coding genes kept, using the mask; (b) values switch from raw counts to the TPM layer; (c) log2(TPM + 1) is applied, so values now run from 0 to about 17.8. It is also now a pandas table, with file IDs as row labels and Ensembl gene IDs as column labels. |
    | 5 | `gene_means` | Series | 19,962 | One number per gene: its average log2(TPM + 1) over the 971 files. Used only to choose genes. |
    | 6 | `log2_tpm_filtered` | DataFrame | 971 × 13,778 | 6,184 genes with mean ≤ 1 are dropped (they are barely expressed, so mostly noise). Samples and values are unchanged. |
    | 7 | `gene_variances` | Series | 13,778 | One number per remaining gene: how much it varies across files, sorted largest first (SCGB2A2 is top at about 20.3). |
    | 8 | `top_genes` | Index of gene IDs | 2,000 | Just the names of the first 2,000 genes in that sorted list. The least variable gene still kept has a variance of about 1.28. |
    | 9 | `filtered_data` | DataFrame | 971 × 2,000 | Only those 2,000 genes are kept, and the columns are now in variance order. Values are still log2(TPM + 1), unchanged. |
    | 10 | `gene_medians` | Series | 2,000 | One number per gene: its median over the 971 files. |
    | 11 | `centered_data` | DataFrame | 971 × 2,000 | Same shape, but each gene's median is subtracted, so every column now has median 0. Values run from about −9.8 to +16.5: positive means higher than usual for that gene, negative means lower. |

    Note: the mean filter keeps 13,778 genes here, not the 13,772 that `pam50_markers.py` keeps, because that notebook uses 981 labelled patients and this one uses 971.
    """)
    return


@app.cell
def _(adata, np, pd):
    # Keep only tumour files that have a PAM50 subtype (971 files, one per patient).
    # Normal-tissue files and tumours without a PAM50 call are left out.
    samples = adata[(adata.obs["pam50"].notnull()) & (adata.obs["tissue_type"] == "Tumor")]

    protein_coding_genes = (samples.var["gene_type"] == "protein_coding").to_numpy()

    log2_tpm = pd.DataFrame(
        np.log2(samples[:, protein_coding_genes].layers["tpm"] + 1),
        index=samples.obs.index,
        columns=samples.var.index[protein_coding_genes],
    )

    log2_tpm
    return log2_tpm, samples


@app.cell
def _(MIN_MEAN_LOG2_TPM, N_TOP_GENES, log2_tpm):
    gene_means = log2_tpm.mean(axis=0)

    log2_tpm_filtered = log2_tpm.loc[:, gene_means > MIN_MEAN_LOG2_TPM]

    gene_variances = log2_tpm_filtered.var(axis=0).sort_values(ascending=False)

    top_genes = gene_variances.head(N_TOP_GENES).index
    filtered_data = log2_tpm_filtered[top_genes]

    filtered_data
    return (filtered_data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Median Center each gene
    For every gene we subtract its median over all samples. After this, a value of 0
    means "typical level for this gene", positive means "higher than usual in this
    sample", negative means "lower than usual".
    This accounts for different baseline expression levels.
    """)
    return


@app.cell
def _(filtered_data):
    gene_medians = filtered_data.median(axis=0)
    centered_data = filtered_data - gene_medians


    #show median of centered data
    centered_data.median(axis=0)
    return (centered_data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pearson correlation distance between samples
    """)
    return


@app.cell
def _(centered_data, pdist):

    sample_distances = pdist(centered_data, metric="correlation")
    return (sample_distances,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Tree and dendrogram
    **Average linkage** defines the distance between two clusters as the *average*
    distance over all pairs (one sample from each cluster).

    The result `sample_linkage` has one row per merge: the two clusters joined,
    the distance at which they were joined, and the size of the new cluster.
    """)
    return


@app.cell
def _(hierarchy, np, pd, sample_distances):
    sample_linkage = hierarchy.linkage(sample_distances, method="average")


    # Show linkages as a table with cluster IDs, distances, and sizes
    _n_samples = sample_linkage.shape[0] + 1
    sample_linkage_table = pd.DataFrame(
        sample_linkage,
        columns=["cluster_a", "cluster_b", "distance", "size"],
    ).astype({"cluster_a": int, "cluster_b": int, "size": int})
    sample_linkage_table.index = pd.Index(
        _n_samples + np.arange(len(sample_linkage_table)), name="new_cluster_id"
    )

    sample_linkage_table
    return (sample_linkage,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dendogram
    """)
    return


@app.cell
def _(N_CLUSTERS, hierarchy, plt, sample_linkage):
    cut_height = (sample_linkage[-(N_CLUSTERS - 1), 2] + sample_linkage[-N_CLUSTERS, 2]) / 2

    dendrogram_fig, dendrogram_ax = plt.subplots(figsize=(14, 5))
    hierarchy.dendrogram(
        sample_linkage,
        ax=dendrogram_ax,
        no_labels=True,
        color_threshold=cut_height,
        above_threshold_color="grey",
    )
    dendrogram_ax.axhline(cut_height, color="black", linestyle="--", linewidth=1)
    dendrogram_ax.set_ylabel("1 − Pearson r")
    dendrogram_ax.set_title(
        f"Samples, average linkage, Pearson correlation (cut into {N_CLUSTERS} clusters)"
    )
    dendrogram_fig
    return


@app.cell
def _(N_CLUSTERS, centered_data, hierarchy, pd, sample_linkage):
    sample_clusters = pd.Series(
        hierarchy.fcluster(sample_linkage, t=N_CLUSTERS, criterion="maxclust"),
        index=centered_data.index,
        name="cluster",
    )
    sample_clusters.value_counts().sort_index().rename("samples")
    return (sample_clusters,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Visualizations
    """)
    return


@app.cell
def _(
    centered_data,
    io,
    mo,
    pd,
    plt,
    sample_clusters,
    sample_linkage,
    samples,
    sns,
):
    # one colour per category for the side strips
    cluster_palette = dict(
        zip(sorted(sample_clusters.unique()), sns.color_palette("tab10", sample_clusters.nunique()))
    )
    pam50_palette = {
        "Luminal A": "#1f4e9c",
        "Luminal B": "#56a0d3",
        "HER2-enriched": "#e377c2",
        "Basal-like": "#d62728",
        "Normal-like": "#2ca02c",
    }

    # Every sample is now a tumour with a PAM50 call, so no tissue strip is needed
    side_colours = pd.DataFrame(
        {
            "cluster": sample_clusters.map(cluster_palette),
            "PAM50": samples.obs["pam50"].astype("string").map(pam50_palette),
        },
        index=centered_data.index,
    )

    heatmap_grid = sns.clustermap(
        centered_data,
        row_linkage=sample_linkage,   # our sample tree from step 6
        col_cluster=True,             # order genes too, for display only
        metric="correlation",         # used for the gene ordering
        method="average",
        row_colors=side_colours,
        cmap="RdBu_r",
        center=0,
        vmin=-3,
        vmax=3,
        xticklabels=False,
        yticklabels=False,
        figsize=(12, 12),
        dendrogram_ratio=(0.15, 0.08),
        cbar_kws={"label": "log2(TPM+1) − gene median"},
        rasterized=True,
    )
    heatmap_grid.ax_heatmap.set_xlabel(f"{centered_data.shape[1]} most variable genes")
    heatmap_grid.ax_heatmap.set_ylabel(f"{centered_data.shape[0]} samples")

    # marimo would draw this figure at double resolution (about 7.4 MB), which is
    # over its output size limit. Save it ourselves at normal resolution (about 3 MB)
    # and show that image instead. The heatmap has 1,193 rows, more than the screen
    # has pixels, so nothing visible is lost.
    _image_buffer = io.BytesIO()
    heatmap_grid.figure.savefig(_image_buffer, format="png", dpi=100, bbox_inches="tight")
    plt.close(heatmap_grid.figure)   # free the figure's memory; we only need the image
    mo.image(_image_buffer.getvalue())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How do the clusters line up with PAM50 subtypes?
    """)
    return


@app.cell
def _(mo, pd, sample_clusters, samples):
    comparison_label = samples.obs["pam50"].astype("string")

    cluster_vs_pam50 = pd.crosstab(sample_clusters, comparison_label, margins=True, normalize="index")

    # Show as percentages: each row (cluster) adds up to 100%
    cluster_vs_pam50_percent = (cluster_vs_pam50 * 100).reset_index()


    def green_by_percent(row_id, column_name, value):
        # Colour each percentage cell: white at 0%, dark green at 100%.
        # marimo calls this later, while drawing the table, so it imports what it
        # needs itself instead of relying on names from other cells.
        from matplotlib import colormaps, colors

        if column_name == "cluster":
            return {}
        background = colors.to_hex(colormaps["Greens"](value / 100))
        text = "white" if value > 60 else "black"   # keep text readable on dark green
        return {"backgroundColor": background, "color": text}


    mo.ui.table(
        cluster_vs_pam50_percent,
        format_mapping={
            _column: "{:.1f}%" for _column in cluster_vs_pam50_percent.columns if _column != "cluster"
        },
        style_cell=green_by_percent,
        selection=None,
        show_column_summaries=False,
    )
    return


if __name__ == "__main__":
    app.run()
