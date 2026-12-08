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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Hierarchical clustering to reproduce PAM50
    """)
    return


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
    from scipy.stats import norm
    from sklearn.cluster import KMeans
    from sklearn.model_selection import train_test_split

    return (
        KMeans,
        ad,
        hierarchy,
        io,
        mo,
        norm,
        np,
        pd,
        pdist,
        plt,
        sns,
        train_test_split,
    )


@app.cell
def _(ad):
    PROJECT_ROOT = "/Users/mahdyar/uniproject/uniproject-code"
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
    What each variable changes to after each step of the pipeline.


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
    return (green_by_percent,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## SigClust on 200 training tumours (Parker et al. 2009 style)

    Parker et al. clustered 189 tumours (median-centred genes, Pearson correlation,
    average linkage) and then "analyzed the sample dendrogram using SigClust" to find
    which clusters are real. The samples inside real clusters became the **prototype**
    samples used to train PAM50.

    We copy that design on **200 tumours**. With all 971 tumours SigClust calls almost
    every split significant (tiny differences become detectable with many samples), so
    the tree breaks into many small groups. 200 is close to the paper's 189.

    The 200 tumours come only from the **training split** of `feature_selection.py`,
    so the test patients stay unseen.

    Steps:

    1. Pick 200 training tumours, keeping the subtype proportions.
    2. Choose the 2,000 most variable genes on those 200 and median-centre them.
    3. Build the sample tree (Pearson correlation distance, average linkage).
    4. Walk the tree from the top with SigClust (rules below).
    5. Compare the final groups with PAM50 and pick the prototype samples.

    The paper's exact SigClust settings are in an online appendix we do not have, so the
    rules here are our reconstruction.
    """)
    return


@app.cell
def _():
    N_SIGCLUST_SAMPLES = 200        # how many training tumours to cluster
    N_SIGCLUST_SIMULATIONS = 100    # simulated "one group" datasets per SigClust test
    SIGCLUST_ALPHA = 0.05           # overall false-split rate for the whole tree
    SIGCLUST_MIN_SIZE = 5           # branches smaller than this are not tested
    SIGCLUST_SEED = 0               # makes the sample choice and simulations repeatable
    return (
        N_SIGCLUST_SAMPLES,
        N_SIGCLUST_SIMULATIONS,
        SIGCLUST_ALPHA,
        SIGCLUST_MIN_SIZE,
        SIGCLUST_SEED,
    )


@app.cell
def _(N_SIGCLUST_SAMPLES, SIGCLUST_SEED, samples, train_test_split):
    # Same split as feature_selection.py: same samples, same settings, so the same
    # 776 training and 195 test tumours. Only the training tumours are used here.
    sigclust_train_ids, _test_ids = train_test_split(
        samples.obs_names,
        test_size=0.2,
        stratify=samples.obs["pam50"],
        random_state=42,
    )

    # 200 of the training tumours, keeping each subtype's share the same
    sigclust_ids, _other_train_ids = train_test_split(
        sigclust_train_ids,
        train_size=N_SIGCLUST_SAMPLES,
        stratify=samples.obs.loc[sigclust_train_ids, "pam50"],
        random_state=SIGCLUST_SEED,
    )

    sigclust_pam50 = samples.obs.loc[sigclust_ids, "pam50"].astype("string")
    sigclust_pam50.value_counts().rename("tumours")
    return sigclust_ids, sigclust_pam50


@app.cell
def _(
    MIN_MEAN_LOG2_TPM,
    N_TOP_GENES,
    hierarchy,
    log2_tpm,
    pdist,
    sigclust_ids,
):
    # Same gene steps as above, but computed on the 200 tumours only
    sigclust_log2_tpm = log2_tpm.loc[sigclust_ids]
    sigclust_expressed = sigclust_log2_tpm.loc[:, sigclust_log2_tpm.mean(axis=0) > MIN_MEAN_LOG2_TPM]
    sigclust_genes = (
        sigclust_expressed.var(axis=0).sort_values(ascending=False).head(N_TOP_GENES).index
    )

    # Median-centre each gene, then build the sample tree
    sigclust_data = sigclust_expressed[sigclust_genes] - sigclust_expressed[sigclust_genes].median(axis=0)
    sigclust_linkage = hierarchy.linkage(
        pdist(sigclust_data, metric="correlation"), method="average"
    )
    sigclust_data.shape
    return sigclust_data, sigclust_linkage


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How SigClust works

    SigClust (Liu et al. 2008) asks: *is this set of samples really more than one group?*

    1. **Statistic.** Split the samples into 2 with k-means and compute the
       **cluster index** = spread inside the two halves ÷ total spread.
       Low means a clean split (0.85 means the split explains 15% of the spread).
    2. **Null model.** One bell-shaped (Gaussian) cloud with the same shape as the data:
       its spread in each direction matches the data's, but never below the background
       noise level, which is estimated from all values in the data.
    3. **Simulate.** Draw many datasets of the same size from that one cloud and compute
       the cluster index of each. If the real index is lower than almost all of them,
       the split is real. The p-value comes from a normal curve fitted to the simulated
       indexes, as in the paper.

    **Walking the tree.** Start at the top. If a node is significant, go down into its
    two branches and test each; if not, the node is one final group. Branches smaller
    than `SIGCLUST_MIN_SIZE` are not tested and their samples stay unassigned.
    Smaller nodes need a smaller p-value: `SIGCLUST_ALPHA × (node size − 1) / (all samples − 1)`.
    This keeps the chance of any false split in the whole tree below `SIGCLUST_ALPHA`
    (the rule used by the `sigclust2` package, Kimes et al. 2017).
    """)
    return


@app.cell
def _(KMeans, hierarchy, norm, np, pd):
    def two_means_index(data, n_init, seed):
        # Split into 2 groups with k-means; return spread inside groups / total spread
        kmeans = KMeans(n_clusters=2, n_init=n_init, random_state=seed).fit(data)
        total_spread = ((data - data.mean(axis=0)) ** 2).sum()
        return kmeans.inertia_ / total_spread


    def sigclust_test(data, n_simulations, rng):
        # Returns the cluster index of the real data and its p-values
        data = np.asarray(data, dtype=float)
        n_samples, n_genes = data.shape
        observed = two_means_index(data, n_init=10, seed=int(rng.integers(1_000_000)))

        # Background noise: a robust standard deviation of all values (MAD / 0.6745)
        noise_sd = np.median(np.abs(data - np.median(data))) / 0.6745

        # Spread of the data in each of its main directions (from the SVD).
        # The null cloud copies these, but never goes below the noise level.
        singular_values = np.linalg.svd(data - data.mean(axis=0), compute_uv=False)
        data_spread = singular_values**2 / (n_samples - 1)
        null_spread = np.full(n_genes, noise_sd**2)
        null_spread[: len(data_spread)] = np.maximum(data_spread, noise_sd**2)

        # Simulate datasets from one Gaussian cloud and compute their cluster index
        simulated = np.array([
            two_means_index(
                rng.standard_normal((n_samples, n_genes)) * np.sqrt(null_spread),
                n_init=3,
                seed=int(rng.integers(1_000_000)),
            )
            for _ in range(n_simulations)
        ])

        p_empirical = np.mean(simulated <= observed)   # share of simulations at least as clean
        p_gaussian = norm.cdf(observed, simulated.mean(), simulated.std(ddof=1))
        return observed, p_empirical, p_gaussian


    def run_sigclust_on_tree(linkage, data, alpha, min_size, n_simulations, seed):
        # Walk the tree from the top and return (one row per test, group of each sample).
        # Group 0 means "unassigned": the sample sits in a branch too small to test.
        data = np.asarray(data, dtype=float)
        n_samples = data.shape[0]
        rng = np.random.default_rng(seed)
        tests = []
        groups = np.zeros(n_samples, dtype=int)

        def visit(node):
            members = node.pre_order()   # row positions of the samples under this node
            if len(members) < min_size:
                return                   # too small: leave unassigned
            observed, p_empirical, p_gaussian = sigclust_test(data[members], n_simulations, rng)
            cutoff = alpha * (len(members) - 1) / (n_samples - 1)
            is_split = p_gaussian < cutoff
            tests.append({
                "node_id": node.id,
                "samples": len(members),
                "cluster_index": observed,
                "p_empirical": p_empirical,
                "p_gaussian": p_gaussian,
                "cutoff": cutoff,
                "split": is_split,
            })
            if is_split:
                visit(node.get_left())
                visit(node.get_right())
            else:
                groups[members] = groups.max() + 1   # a final group

        visit(hierarchy.to_tree(linkage))
        return pd.DataFrame(tests), groups

    return (run_sigclust_on_tree,)


@app.cell
def _(
    N_SIGCLUST_SIMULATIONS,
    SIGCLUST_ALPHA,
    SIGCLUST_MIN_SIZE,
    SIGCLUST_SEED,
    pd,
    run_sigclust_on_tree,
    sigclust_data,
    sigclust_linkage,
):
    # About 10 seconds
    sigclust_tests, _groups = run_sigclust_on_tree(
        sigclust_linkage,
        sigclust_data,
        alpha=SIGCLUST_ALPHA,
        min_size=SIGCLUST_MIN_SIZE,
        n_simulations=N_SIGCLUST_SIMULATIONS,
        seed=SIGCLUST_SEED,
    )
    sigclust_groups = pd.Series(_groups, index=sigclust_data.index, name="group")

    # One row per test, from the top of the tree down
    sigclust_tests
    return (sigclust_groups,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Final groups against PAM50
    Each row is one final group (with its size) and adds up to 100%.
    "Unassigned" are samples in branches too small to test.
    """)
    return


@app.cell
def _(green_by_percent, mo, pd, sigclust_groups, sigclust_pam50):
    sigclust_vs_pam50_percent = pd.crosstab(sigclust_groups, sigclust_pam50, normalize="index") * 100

    # Groups 1, 2, 3 … in order, then the unassigned samples (group 0) last
    sigclust_vs_pam50_percent = sigclust_vs_pam50_percent.loc[
        sorted(sigclust_vs_pam50_percent.index, key=lambda g: (g == 0, g))
    ]

    # Row labels such as "Group 3 (n=31)"
    _sizes = sigclust_groups.value_counts()
    sigclust_vs_pam50_percent.index = [
        f"Unassigned (n={_sizes[g]})" if g == 0 else f"Group {g} (n={_sizes[g]})"
        for g in sigclust_vs_pam50_percent.index
    ]
    sigclust_vs_pam50_percent = sigclust_vs_pam50_percent.rename_axis("cluster").reset_index()

    mo.ui.table(
        sigclust_vs_pam50_percent,
        format_mapping={
            _column: "{:.1f}%" for _column in sigclust_vs_pam50_percent.columns if _column != "cluster"
        },
        style_cell=green_by_percent,
        selection=None,
        show_column_summaries=False,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Prototype samples
    A sample is a **prototype** when it is in a final group *and* its PAM50 subtype is
    that group's most common subtype. These are the "clear-cut" samples; Parker et al.
    kept 122 of 189 this way.
    """)
    return


@app.cell
def _(pd, sigclust_groups, sigclust_pam50):
    # Most common PAM50 subtype in each final group
    sigclust_main_subtype = (
        sigclust_pam50[sigclust_groups > 0]
        .groupby(sigclust_groups[sigclust_groups > 0])
        .agg(lambda labels: labels.value_counts().index[0])
    )

    sigclust_is_prototype = (sigclust_groups > 0) & (
        sigclust_pam50 == sigclust_groups.map(sigclust_main_subtype)
    )
    sigclust_prototype_ids = sigclust_is_prototype[sigclust_is_prototype].index

    # How many prototypes per subtype
    pd.crosstab(
        sigclust_pam50,
        sigclust_is_prototype.map({True: "prototype", False: "not prototype"}),
        margins=True,
    )
    return


if __name__ == "__main__":
    app.run()
