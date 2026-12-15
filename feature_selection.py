# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anndata>=0.13.4",
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "numpy>=2.5.5",
#     "pandas>=3.1.1",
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
    import anndata as ad
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import sklearn as sk
    import pylimma as pl    # python port of limma
    from itertools import combinations
    import plotly.express as px

    PROJECT_ROOT = "/Users/mahdyar/uniproject/uniproject-code"
    DATA_FILE = PROJECT_ROOT + "/Processed/tcga_brca.h5ad"
    return DATA_FILE, ad, combinations, mo, np, pd, pl, plt, px, sk


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We create our train/test split. Each patient has one file, so we can split by patient. We only include patients that have both pam50 and tissue_type information in our initial cohort.
    """)
    return


@app.cell
def _(DATA_FILE, ad):

    adata = ad.read_h5ad(DATA_FILE)

    # get cohort (patients with pam50 and tumor)
    cohort_adata = adata[(adata.obs["pam50"].notnull()) & (adata.obs["tissue_type"] == "Tumor")]

    # table showing files per patient
    files_per_patient = cohort_adata.obs.groupby("case_id").size()
    files_per_patient.value_counts()
    return (cohort_adata,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Train/Test Split
    """)
    return


@app.cell
def _(cohort_adata, sk):

    # split
    train_ids, test_ids = sk.model_selection.train_test_split(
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
    return (train_adata,)


@app.cell
def _(train_adata):
    # use only protein coding genes for feature selection
    protein_coding_genes = train_adata.var.index[train_adata.var["gene_type"] == "protein_coding"]
    len(protein_coding_genes)
    return (protein_coding_genes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Get log2 mean of all paitents for each gene
    Also filter out genes that have a low expression. mean < 1.
    """)
    return


@app.cell
def _(np, pd, protein_coding_genes, train_adata):
    # get log2(tpm + 1)
    train_log = pd.DataFrame(
        np.log2(train_adata[:, protein_coding_genes].layers["tpm"] + 1),
        index=train_adata.obs.index,
        columns=protein_coding_genes,
    )
    train_log.head()
    return (train_log,)


@app.cell
def _(pd, train_adata, train_log):
    # use genes with log2(tpm + 1) mean of at least1
    train_expression_mean = train_log.mean(axis=0)
    meaningful_genes_index = train_expression_mean[train_expression_mean >= 1].index

    # show mean expression of meaningful genes
    pd.DataFrame({
        "gene_name": train_adata.var.loc[meaningful_genes_index, "gene_name"],
        "mean_log2_tpm_expression": train_expression_mean[meaningful_genes_index],
    }).sort_values("mean_log2_tpm_expression", ascending=False)
    return (meaningful_genes_index,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **`train_expression`**: The training set expression data, with samples as rows and genes as columns. `sample * gene`
    """)
    return


@app.cell
def _(meaningful_genes_index, train_log):
    train_expressions = train_log[meaningful_genes_index]
    train_expressions.head()
    return (train_expressions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Define subtype contrasts
    **`limma_design`**: The design matrix for the limma model, which includes the subtype information for each sample. `sample * subtype`
    """)
    return


@app.cell
def _(pd, train_adata):
    SHORT_SUBTYPE_NAMES = {
        "Luminal A": "LumA",
        "Luminal B": "LumB",
        "HER2-enriched": "Her2",
        "Basal-like": "Basal",
        "Normal-like": "Normal",
    }

    train_groups = train_adata.obs["pam50"].map(SHORT_SUBTYPE_NAMES)

    # one hot encoding
    limma_design = pd.get_dummies(train_groups).astype(float)
    limma_design.head()
    return (limma_design,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here we create the combinations limma should evaluate. Each column is a combination and that column shows the formula for that combination. For example, the first column is the LumA-LumB comparison, and the formula is "LumA - LumB".

    Limma accepts contrasts as "TypeA-TypeB".
    """)
    return


@app.cell
def _(combinations, limma_design, pl):
    # create acceptable contrast format
    contrast_names = [f"{a}-{b}" for a, b in combinations(list(limma_design.columns), 2)]

    # feed contrasts to limma
    limma_contrasts = pl.make_contrasts(*contrast_names, levels=list(limma_design.columns))
    limma_contrasts
    return contrast_names, limma_contrasts


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Fit limma on the `limma_design` matrix.
    The genes are in `train_expressions`, which is a matrix of `samples * genes`. The design matrix is `limma_design`, which is a matrix of `samples * subtypes`.
    `lm_fit` wants genes as rows and samples as columns, hence the .T
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each contrast will give a list of all genes and related statistics. Here we show the LumA-LumB contrast as an example. The columns are:
    - **gene_id**: the gene identifier
    - **log_fc**: log2 fold change between the two subtypes in the contrast. log2 of LumA mean minus the LumB mean. +1 means a twice as high expression in LumA and −1 means twice as high in LumB.
    - **ave_expr**: the gene's average log2(TPM + 1) over all training patients. regardless of subtype.
    - **t**: the moderated t-statistic for the contrast. log_fc divided by its uncertainty after limma's variance sharing. The further from 0, the stronger the evidence. Its sign matches log_fc.
    - **p_value**: the p-value for the contrast.
    - **adj_p_value**: the p-value adjusted for multiple testing using the Benjamini-Hochberg method. This is the value we use to determine significance.
    - **b**: the B-statistic, the log-odds that the gene really differs. Above 0 means more likely than not. It ranks genes the same way as p_value.
    """)
    return


@app.cell
def _(limma_contrasts, limma_design, pl, train_adata, train_expressions):
    _fit = pl.lm_fit(train_expressions.T, limma_design)    # five subtype means per gene
    _fit = pl.contrasts_fit(_fit, limma_contrasts)  # the 10 pairwise differences
    limma_fit = pl.e_bayes(_fit, trend=True)        # moderated t-statistics and p-values
    pl.top_table(limma_fit, coef="LumA-LumB", number=10).join(train_adata.var["gene_name"])
    return (limma_fit,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Get one gene list of **significant genes** for each contrast.

    Significant genes are defined as:
    - p-value below 0.05
    - At least a two-fold difference, which is an absolute log2 fold change above 1 (log_fc=1).

    With about 776 patients nearly every real difference is significant, so the two-fold rule is what keeps the lists to a sensible length
    """)
    return


@app.cell
def _(contrast_names, limma_fit, np, pd, pl):
    # a dictionary of dataframes, one for each contrast
    de_tables = {
        name: pl.top_table(
            limma_fit, coef=name, number=np.inf, sort_by="p", p_value=0.05, lfc=1
        )
        for name in contrast_names
    }

    # get number of DE genes for each contrast from the dictionary of dataframes
    pd.Series({name: len(table) for name, table in de_tables.items()}, name="No. of DE genes")
    return (de_tables,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Build limmaN: Top N genes of each list.
    """)
    return


@app.cell
def _(de_tables, pd):
    # return gene_id of top N genes of each contrast
    def limma_n(n):
        genes = set()
        for table in de_tables.values():
            genes.update(table.index[:n])  # tables are already sorted, most significant first
        return sorted(genes)

    N_values = [10, 20, 50, 100, 200]

    pd.Series({n: len(limma_n(n)) for n in N_values}, name="genes in limmaN")
    return N_values, limma_n


@app.cell
def _(limma_n, train_adata):
    limma50_table = train_adata.var.loc[limma_n(50), ["gene_name"]]
    limma50_table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save the limmaN gene lists to a CSV

    We write the genes to a CSV so another script (for example the model training script) can load them without rerunning limma.

    The file has **one row per gene** that appears in at least one limmaN list:
    - **gene_id**: the Ensembl ID, which is the column name in the AnnData object (`adata.var_names`)
    - **gene_name**: the gene symbol, easier for people to read
    - **limma10, limma20, ...**: `True` if the gene is in that list. Every gene in limma10 is also in limma20 and so on, because a bigger N only adds genes.

    To use it in another script:
    ```python
    genes = pd.read_csv("Processed/limma_genes.csv")
    limma50_ids = genes.loc[genes["limma50"], "gene_id"].tolist()
    X = adata[:, limma50_ids]
    ```

    **Watch out:** these genes were picked using only the **training** patients. The other script has to use the same train/test split (same `test_size`, `stratify` and `random_state=42`). If not, some test patients will have helped choose the genes, and that leaks information into the test score.
    """)
    return


@app.cell
def _(DATA_FILE, N_values, limma_n, mo, pd, train_adata):
    # the biggest N holds every gene, since each smaller list sits inside it
    _all_ids = limma_n(max(N_values))

    # start with the gene IDs and their symbols
    limma_genes_table = pd.DataFrame({
        "gene_id": _all_ids,
        "gene_name": train_adata.var.loc[_all_ids, "gene_name"].to_numpy(),
    })

    # one True/False column per N: is this gene in limmaN?
    for _n in N_values:
        limma_genes_table[f"limma{_n}"] = limma_genes_table["gene_id"].isin(limma_n(_n))

    # save the CSV in the same folder as the AnnData file
    LIMMA_GENES_FILE = DATA_FILE.rsplit("/", 1)[0] + "/limma_genes.csv"
    limma_genes_table.to_csv(LIMMA_GENES_FILE, index=False)  # index=False: the row numbers are not data

    mo.vstack([
        mo.md(f"Saved **{len(limma_genes_table)}** genes to `{LIMMA_GENES_FILE}`"),
        limma_genes_table,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Display Volcano plots
    The x-axis shows the log2 fold change (log_fc), and the y-axis shows the -log10 p-value. Genes that are significantly differentially expressed will appear in the upper left and upper right corners of the plot.
    Genes on the right are more highly expressed in the first subtype of the contrast, and vice versa.
    The further the gene is from the x=0 line, the larger the difference in expression between the two subtypes. The further up the gene is, the more statistically significant the difference is.

    *This part was written by an llm as it is not substancial to the project*
    """)
    return


@app.cell
def _(limma_fit, np, pl, train_adata):
    # builds the volcano table for one contrast; used by the interactive plot and the grid below
    def volcano_table(contrast):
        volcano = pl.top_table(limma_fit, coef=contrast, number=limma_fit.nrow)
        volcano = volcano.join(train_adata.var["gene_name"])   # add gene symbols
        volcano["neg_log10_p"] = -np.log10(volcano["p_value"].clip(lower=1e-300))  # very small p-values round to 0
        volcano["DE"] = (volcano["adj_p_value"] < 0.05) & (volcano["log_fc"].abs() > 1)
        return volcano

    return (volcano_table,)


@app.cell
def _(px, volcano_table):
    # interactive volcano plot for one contrast (hover shows the gene name)
    def volcano_figure(contrast):
        figure = px.scatter(
            volcano_table(contrast).reset_index(),   # Ensembl ID becomes a normal column
            x="log_fc",
            y="neg_log10_p",
            color="DE",
            color_discrete_map={True: "crimson", False: "lightgrey"},
            hover_name="gene_name",             # bold title of the hover box
            hover_data=["gene", "adj_p_value"], # extra lines in the hover box
            render_mode="webgl",                # keeps ~13k points smooth
            title=contrast,
        )
        return figure

    return (volcano_figure,)


@app.cell
def _(contrast_names, mo):
    contrast_picker = mo.ui.dropdown(contrast_names, value=contrast_names[0], label="Contrast")
    contrast_picker
    return (contrast_picker,)


@app.cell
def _(contrast_picker, mo, volcano_figure):
    volcano_plot = mo.ui.plotly(volcano_figure(contrast_picker.value))
    volcano_plot
    return


@app.cell
def _(contrast_names, np, plt, volcano_table):
    # all 10 contrasts at once as one static image: 2 rows of 5 panels.
    # matplotlib sends a picture, not every point, so the output stays small.
    volcano_grid, _axes = plt.subplots(2, 5, figsize=(20, 8), sharex=True, sharey=True)

    # walk through the panels and the contrasts together
    for _ax, _contrast in zip(_axes.flat, contrast_names):
        _volcano = volcano_table(_contrast)
        _ax.scatter(
            _volcano["log_fc"],
            _volcano["neg_log10_p"],
            s=3,
            c=np.where(_volcano["DE"], "crimson", "lightgrey"),
        )
        _ax.axvline(-1, linestyle="--", color="grey")
        _ax.axvline(1, linestyle="--", color="grey")
        _ax.set_title(f"{_contrast}  ({_volcano['DE'].sum()} DE genes)")

    # one shared label per axis instead of ten
    volcano_grid.supxlabel("log2 fold change (first subtype minus second)")
    volcano_grid.supylabel("-log10 p-value")
    volcano_grid.tight_layout()
    volcano_grid
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compare limmaN with the PAM50 genes

    How many of the genes limma picked are also in the published PAM50 panel, and is that more than we would get by chance? We check this for limma10, limma20 and limma50.

    - **Observed vs expected overlap**: the expected overlap is what we would see if limma picked the same number of genes at random from the universe: (genes selected) × (PAM50 genes in the universe) / (genes in the universe). Observed divided by expected is the **fold enrichment**.
    - **Fisher's exact test** (`alternative="greater"`): the probability of an overlap at least this big if the selection were random. A small p-value means the overlap is bigger than chance. The **odds ratio** (a·d)/(b·c) is above 1 when PAM50 genes are more likely to be selected than other genes.
    - **Jaccard index**: the overlap divided by the number of genes in either set, a / (a + b + c). 1 means the two sets are identical and 0 means they share nothing. It stays small when one set is much bigger than the other, even if the smaller set sits fully inside the bigger one.
    """)
    return


@app.cell
def _():
    from scipy import stats
    # The 50 PAM50 genes, by gene symbol.
    # Source: `pam50$centroids.map` in the genefu R/Bioconductor package
    # (https://github.com/bhklab/genefu, file data/pam50.rda), which holds the PAM50
    # centroids published with Parker et al. 2009, J Clin Oncol 27:1160-1167 (online appendix).
    # genefu still uses three old gene symbols that our data (GENCODE v36) renamed.
    # Same genes, same Entrez IDs:
    #   CDCA1 -> NUF2 (83540), KNTC2 -> NDC80 (10403), ORC6L -> ORC6 (23594)
    PAM50_GENE_SYMBOLS = sorted("""
        ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5
        EGFR ERBB2 ESR1 EXO1 FGFR4 FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT
        MDM2 MELK MIA MKI67 MLPH MMP11 MYBL2 MYC NAT1 NDC80 NUF2 ORC6 PGR PHGDH PTTG1
        RRM2 SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T
    """.split())
    assert len(PAM50_GENE_SYMBOLS) == 50
    return PAM50_GENE_SYMBOLS, stats


@app.cell
def _(PAM50_GENE_SYMBOLS, mo, pd, train_adata, train_expressions, train_log):
    # the universe: every gene that went into limma (Ensembl IDs)
    limma_universe = pd.Index(train_expressions.columns)

    # find the PAM50 symbols in our gene table (its index is the Ensembl ID)
    pam50_lookup = train_adata.var.loc[
        train_adata.var["gene_name"].isin(PAM50_GENE_SYMBOLS), ["gene_name", "gene_type"]
    ].copy()
    assert pam50_lookup["gene_name"].is_unique  # each PAM50 symbol matches only one Ensembl ID
    pam50_lookup["in_universe"] = pam50_lookup.index.isin(limma_universe)
    # training mean of log2(TPM + 1); empty for a gene that is not protein-coding
    pam50_lookup["train_mean"] = train_log.reindex(columns=pam50_lookup.index).mean()

    # the Ensembl IDs of the PAM50 genes we compare against
    pam50_ids = pam50_lookup.index[pam50_lookup["in_universe"]]

    # list the PAM50 genes we had to drop, and why
    _dropped = []
    for _symbol in sorted(set(PAM50_GENE_SYMBOLS) - set(pam50_lookup["gene_name"])):
        _dropped.append(f"- **{_symbol}**: not found in our gene table")
    for _row in pam50_lookup[~pam50_lookup["in_universe"]].itertuples():
        if _row.gene_type != "protein_coding":
            _dropped.append(f"- **{_row.gene_name}**: not a protein-coding gene")
        else:
            _dropped.append(
                f"- **{_row.gene_name}**: expressed too low "
                f"(training mean log2(TPM + 1) = {_row.train_mean:.2f}, below 1)"
            )

    mo.md(
        f"**{len(pam50_ids)} of {len(PAM50_GENE_SYMBOLS)}** PAM50 genes are in the limma universe "
        f"of {len(limma_universe):,} genes."
        + ("\n\nDropped:\n\n" + "\n".join(_dropped) if _dropped else "")
    )
    return limma_universe, pam50_ids


@app.cell
def _(limma_universe, pam50_ids, pd, stats, train_adata):
    # all the overlap numbers for one selected gene set (a list of Ensembl IDs) against PAM50
    def compare_with_pam50(selected_ids):
        universe = set(limma_universe)
        selected = set(selected_ids)
        pam50 = set(pam50_ids)
        assert selected <= universe  # limma can only select genes it was given

        # the four boxes of the 2x2 table
        overlap = len(selected & pam50)           # a: selected and in PAM50
        selected_only = len(selected - pam50)     # b: selected, not in PAM50
        pam50_only = len(pam50 - selected)        # c: in PAM50, not selected
        neither = len(universe - selected - pam50)  # d: all the other genes
        contingency = pd.DataFrame(
            [[overlap, selected_only], [pam50_only, neither]],
            index=["selected by limma", "not selected"],
            columns=["in PAM50", "not in PAM50"],
        )

        # one-sided Fisher's exact test: is the overlap bigger than chance?
        fisher = stats.fisher_exact(contingency.to_numpy(), alternative="greater")

        # the overlap we would expect if limma picked its genes at random from the universe
        expected = len(selected) * len(pam50) / len(universe)

        return {
            "contingency": contingency,
            "genes selected": len(selected),
            "observed overlap": overlap,
            "expected overlap": expected,
            "fold enrichment": overlap / expected,
            "odds ratio": fisher.statistic,
            "Fisher p-value": fisher.pvalue,
            "Jaccard index": overlap / len(selected | pam50),
            "shared genes": sorted(train_adata.var.loc[list(selected & pam50), "gene_name"]),
        }

    return (compare_with_pam50,)


@app.cell
def _(compare_with_pam50, limma_n):
    # run the comparison for each gene set, using limma_n from the limmaN section above
    # (add 100 or 200 to the list to compare bigger sets too)
    PAM50_COMPARISON_N = [10, 20, 50]
    pam50_comparisons = {f"limma{n}": compare_with_pam50(limma_n(n)) for n in PAM50_COMPARISON_N}
    return (pam50_comparisons,)


@app.cell
def _(pam50_comparisons, pd):
    # one row per gene set: the overlap with PAM50 and the statistics that test it
    pam50_overlap_summary = pd.DataFrame([
        {
            "gene set": name,
            "genes selected": result["genes selected"],
            "observed overlap": result["observed overlap"],
            "expected overlap": round(result["expected overlap"], 2),
            "fold enrichment": round(result["fold enrichment"], 1),
            "odds ratio": round(result["odds ratio"], 1),
            "Fisher p-value (one-sided)": f"{result['Fisher p-value']:.1e}",
            "Jaccard index": round(result["Jaccard index"], 3),
            # the names of the genes counted in "observed overlap"
            "shared genes": ", ".join(result["shared genes"]) or "none",
        }
        for name, result in pam50_comparisons.items()
    ]).set_index("gene set")
    pam50_overlap_summary
    return


if __name__ == "__main__":
    app.run()
