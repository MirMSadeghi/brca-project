# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anndata>=0.13.4",
#     "numpy>=2.5.5",
#     "pandas>=3.1.1",
# ]
# ///
"""Build the TCGA-BRCA AnnData file: Processed/tcga_brca.h5ad

Run it from anywhere with:

    python build_anndata.py

What it does
------------
Reads the TCGA-BRCA gene-expression files listed in the GDC sample sheets (1,111 primary
tumours and 113 normal-tissue samples, 1,224 files), leaves out the 11 patients who have more
than one tumour file, joins the remaining 1,193 files into one big matrix, attaches the labels
we have for each sample, and saves everything as one .h5ad file. Later notebooks load that one
file in seconds instead of re-reading over a thousand text files.

What is AnnData?
----------------
AnnData ("annotated data") is a standard Python container for gene-expression data: one big
matrix with a label table glued to each side.

                          var: one row per GENE (gene_name, gene_type)
                        ┌───────────────────────────────────────────┐
     obs: one row       │                                           │
     per SAMPLE         │   X: the expression numbers               │
     (patient,          │      rows    = samples (1,193 files)      │
      tissue type,      │      columns = genes   (60,660)           │
      PAM50, ...)       │                                           │
                        └───────────────────────────────────────────┘
     layers: more matrices with the same rows and columns (TPM, FPKM-UQ)
     uns:    free-form notes ("unstructured"), e.g. how the file was made

Row i of X always belongs to row i of obs, and column j of X always belongs to row j of var.
When you take a subset (for example only the tumours), AnnData keeps all of these lined up.
"""

import json  # reads the clinical .json file
import time  # measures how long each step takes
from datetime import date  # stamps today's date into the saved file
from pathlib import Path  # file paths that work on every operating system

import anndata as ad  # AnnData: one matrix of numbers plus label tables for its rows and columns
import numpy as np  # fast arrays of numbers
import pandas as pd  # tables (DataFrames)

# =============================================================================================
# Step 0: settings. All file locations and choices live here, so you only ever edit them here.
# =============================================================================================

# The folder this script sits in (the project folder). Every other path is built from it,
# so the script works no matter which folder you run it from.
ROOT = Path(__file__).resolve().parent

TUMOUR_SHEET = ROOT / "Data" / "gdc_sample_sheet.2026-09-28.tsv"
NORMAL_SHEET = ROOT / "DataNormal" / "gdc_sample_sheet.normal.2026-10-13.tsv"

CLINICAL_JSON = ROOT / "Data" / "clinical.cart.2026-09-28.json"
PAM50_TSV = ROOT / "Labels" / "pam50_tcga_pancan_atlas_2018.tsv"

OUTPUT_H5AD = ROOT / "Processed" / "tcga_brca.h5ad"

# Which expression columns to keep from each file, and the short name each one gets.
# "counts" becomes the main matrix X; every other entry becomes a layer.
# To also keep plain FPKM, add  "fpkm": "fpkm_unstranded"  (makes the file ~300 MB bigger).
MEASURES = {
    "counts": "unstranded",
    "tpm": "tpm_unstranded",
    "fpkm_uq": "fpkm_uq_unstranded",
}

# Leave out every patient who has more than one tumour file (11 patients, 27 tumour files
# plus their 4 normal files), so each patient has exactly one tumour sample. Set to False
# to keep them all.
DROP_REPEATED_TUMOUR_PATIENTS = True

# Readable names for the short PAM50 codes in the label file.
# Note that "Normal-like" is a tumour subtype, not normal tissue.
PAM50_NAMES = {
    "LumA": "Luminal A",
    "LumB": "Luminal B",
    "Her2": "HER2-enriched",
    "Basal": "Basal-like",
    "Normal": "Normal-like",
}


# =============================================================================================
# Step 1: the sample sheets, one row per expression file
# =============================================================================================
# The sample sheets come from the GDC download. Each row is one expression file and tells us
# which patient (case_id, e.g. TCGA-A7-A0DC) and which tissue sample (sample_id, e.g.
# TCGA-A7-A0DC-01A) it was measured from.
#
# A TCGA sample barcode ends in a code like 01A: 01 means primary tumour, 11 means normal
# tissue, and the letter is the vial, so 01B is a second piece of the same tumour.


def read_sample_sheets():
    """Return one table with a row per expression file listed in the two sample sheets."""
    # Read both sample sheets (tab-separated text files) into tables.
    tumour = pd.read_csv(TUMOUR_SHEET, sep="\t")
    normal = pd.read_csv(NORMAL_SHEET, sep="\t")

    # Remember which top-level folder each file lives in, so we can build its path below.
    tumour["folder"] = "Data"
    normal["folder"] = "DataNormal"

    # Stack the two tables on top of each other: one row per expression file.
    both = pd.concat([tumour, normal], ignore_index=True)

    # Keep the columns we need and give them short names without spaces.
    sheet = both.rename(
        columns={
            "File ID": "file_id",  # GDC's unique ID for the file (also its folder name)
            "File Name": "file_name",
            "Case ID": "case_id",  # the patient
            "Sample ID": "sample_id",  # the tissue sample the RNA came from
            "Tissue Type": "tissue_type",  # Tumor or Normal
            "Preservation Method": "preservation_method",  # OCT (frozen), FFPE or Unknown
        }
    )[["file_id", "file_name", "folder", "case_id", "sample_id", "tissue_type", "preservation_method"]]

    # Path of each file relative to the project folder: <folder>/<File ID>/<File Name>
    sheet["file_path"] = sheet["folder"] + "/" + sheet["file_id"] + "/" + sheet["file_name"]
    sheet = sheet.drop(columns="folder")

    # The last three characters of the sample barcode, e.g. "01A" (see the comment above).
    sheet["sample_code"] = sheet["sample_id"].str[-3:]

    # How many files this patient has for this tissue type. Usually 1, but a few tumours were
    # sequenced 2 or 3 times (step 1b removes those patients).
    sheet["files_per_case"] = sheet.groupby(["case_id", "tissue_type"])["file_id"].transform("count")
    return sheet


# =============================================================================================
# Step 1b: leave out patients with more than one tumour file
# =============================================================================================
# 11 patients have two or three tumour files (different vials such as 01A and 01B, or the same
# sample sequenced again). Keeping several files of one patient would give that patient extra
# weight, and the files could end up on both sides of a train/test split. Instead of choosing
# one file for each of them, we leave these patients out completely: all their tumour files
# AND their normal-tissue files. This costs 11 of 1,095 patients (1%).
#
# Two of them were already flagged for other reasons: TCGA-A7-A0DC is DCIS (not invasive
# cancer) and TCGA-AC-A2QH has a very high number of unmapped reads.


def drop_repeated_tumour_patients(sheet):
    """Return (kept files, list of excluded patients)."""
    # Patients with more than one tumour file.
    is_repeated = (sheet["tissue_type"] == "Tumor") & (sheet["files_per_case"] > 1)
    repeated = sorted(sheet.loc[is_repeated, "case_id"].unique())

    # The files we actually use: drop every file (tumour or normal) of those patients.
    excluded = repeated if DROP_REPEATED_TUMOUR_PATIENTS else []
    kept = sheet[~sheet["case_id"].isin(excluded)].reset_index(drop=True)

    # Report what was removed, per tissue type.
    removed_counts = sheet[sheet["case_id"].isin(excluded)]["tissue_type"].value_counts()
    print(f"  Patients with more than one tumour file: {len(repeated)} ({', '.join(repeated)})")
    print(
        f"  Left out: {len(excluded)} patients, {removed_counts.get('Tumor', 0)} tumour files "
        f"and {removed_counts.get('Normal', 0)} normal files"
    )
    return kept, excluded


def check_files_on_disk(sheet, samples):
    """Make sure every listed file exists, and report expression files that are not listed."""
    # Check 1: every file listed in the sheets must exist on disk.
    missing = [p for p in sheet["file_path"] if not (ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed files are missing, for example {missing[:3]}")

    # Check 2: which expression files are on disk but NOT listed in a sheet? We expect 7 extra
    # tumour files. They are left out because the sheets do not tell us what kind of sample
    # they are.
    on_disk = {
        str(p.relative_to(ROOT))
        for folder in ("Data", "DataNormal")
        for p in (ROOT / folder).glob("*/*.rna_seq.augmented_star_gene_counts.tsv")
    }
    unlisted = sorted(on_disk - set(sheet["file_path"]))

    sheet_counts = sheet["tissue_type"].value_counts()
    counts = samples["tissue_type"].value_counts()
    print(
        f"  Files listed in the sample sheets: {len(sheet):,} ({sheet_counts.get('Tumor', 0):,} tumour, "
        f"{sheet_counts.get('Normal', 0):,} normal), all present on disk"
    )
    print(f"  Expression files on disk that are not in a sheet, and so left out: {len(unlisted)}")
    print(
        f"  Files used: {len(samples):,} ({counts.get('Tumor', 0):,} tumour, "
        f"{counts.get('Normal', 0):,} normal) from {samples['case_id'].nunique():,} patients"
    )


# =============================================================================================
# Step 2: the gene table (var), taken from the first expression file
# =============================================================================================
# Each file is a table with one row per gene. The first line of the file
# ("# gene-model: GENCODE v36") is a comment, so we skip it with skiprows=1; otherwise pandas
# would treat it as the header and every column name would be wrong.
#
# The columns are:
#   gene_id              Ensembl gene ID, e.g. ENSG00000141736.14 (.14 = annotation version). Unique.
#   gene_name            Gene symbol, e.g. ERBB2. Easier to read, but a few symbols appear twice.
#   gene_type            protein_coding, lncRNA, pseudogene and so on.
#   unstranded           RAW READ COUNT: how many sequencing reads landed on this gene. Whole
#                        numbers. Depends on sequencing depth, so not directly comparable between
#                        samples. limma-voom and DESeq2 want these.
#   stranded_first/second  Counts split by DNA strand. They split each gene roughly in half here,
#                        a sign the libraries are unstranded, so we use "unstranded".
#   tpm_unstranded       TPM (transcripts per million): corrected for gene length and depth, so
#                        every sample adds up to one million.
#   fpkm_unstranded      FPKM: an older length and depth correction.
#   fpkm_uq_unstranded   FPKM-UQ: FPKM scaled by the sample's upper-quartile (75th percentile)
#                        gene count instead of the total. Often used in TCGA papers.
#
# The first four rows (N_unmapped, N_multimapping, N_noFeature, N_ambiguous) are not genes.
# They are summary numbers from the STAR aligner about reads that could not be counted towards
# any gene. We keep them as quality-control columns and remove them from the gene table.


def read_gene_table(first_file):
    """Return the gene table: Ensembl ID as row name, gene_name and gene_type as columns."""
    example = pd.read_csv(ROOT / first_file, sep="\t", skiprows=1)
    # Drop the 4 STAR summary rows (their gene_id starts with "N_"), then use the unique
    # Ensembl ID as the row name and keep the symbol and type as columns.
    genes = example[~example["gene_id"].str.startswith("N_")].set_index("gene_id")[["gene_name", "gene_type"]]
    print(f"  {len(genes):,} genes in every file")
    return genes


# =============================================================================================
# Step 3: read all expression files into matrices
# =============================================================================================
# This is the slow step (about a minute). For each file we:
#   1. read only the columns listed in MEASURES,
#   2. split off the 4 STAR summary rows,
#   3. check that the genes are exactly the same, in the same order, as in the first file
#      (otherwise column j would mean different genes for different samples), and
#   4. copy the numbers into row i of each matrix.
#
# We create the empty matrices first and fill them row by row, which is much faster and uses
# less memory than gluing over a thousand tables together. Raw counts are whole numbers, so
# they are stored as 32-bit integers (int32). TPM and FPKM-UQ are stored as 32-bit decimals
# (float32), which keep about 7 significant digits and use half the memory of the default.


def read_expression_matrices(samples, genes):
    """Return ({measure name: files × genes matrix}, table of STAR summary numbers per file)."""
    # Empty matrices to fill: one row per file, one column per gene.
    n_files, n_genes = len(samples), len(genes)
    matrices = {
        name: np.zeros((n_files, n_genes), dtype=np.int32 if name == "counts" else np.float32)
        for name in MEASURES
    }

    gene_order = genes.index.to_numpy()  # the reference gene order, from the first file
    columns = ["gene_id", *MEASURES.values()]  # the only columns we read from each file
    star_rows = []  # the 4 STAR summary numbers of each file

    for i, path in enumerate(samples["file_path"]):
        table = pd.read_csv(ROOT / path, sep="\t", skiprows=1, usecols=columns)

        # Split the 4 STAR summary rows from the gene rows.
        is_summary = table["gene_id"].str.startswith("N_")
        summary = table[is_summary]
        table = table[~is_summary]

        # Safety check: same genes, same order, as the first file.
        if not np.array_equal(table["gene_id"].to_numpy(), gene_order):
            raise ValueError(f"The genes in {path} differ from the first file")

        # Copy each measure into row i of its matrix.
        for name, column in MEASURES.items():
            matrices[name][i, :] = table[column].to_numpy()

        # e.g. {"N_unmapped": 2540980, "N_multimapping": 7838441, ...}, from the raw-count column
        star_rows.append(dict(zip(summary["gene_id"], summary[MEASURES["counts"]])))

        # A simple progress report every 100 files, so you can see it is still working.
        if (i + 1) % 100 == 0 or i + 1 == n_files:
            print(f"  read {i + 1:,} / {n_files:,} files", flush=True)

    # One row per file, named like the obs rows below (by File ID).
    star_summary = pd.DataFrame(star_rows, index=samples["file_id"]).rename(
        columns={
            "N_unmapped": "star_unmapped",
            "N_multimapping": "star_multimapping",
            "N_noFeature": "star_no_feature",
            "N_ambiguous": "star_ambiguous",
        }
    )

    sizes = ", ".join(f"{name} {m.nbytes / 1e6:,.0f} MB" for name, m in matrices.items())
    print(f"  Matrix shape (files × genes): {n_files:,} × {n_genes:,}. Memory used: {sizes}")
    return matrices, star_summary


# =============================================================================================
# Step 4: labels from the clinical file (same rules as section 2 of eda.ipynb)
# =============================================================================================
# All of these labels are per PATIENT.
#   * Histology comes from the patient's *primary* diagnosis record (some patients also have
#     records for a metastasis, a recurrence or another cancer). primary_diagnosis keeps the
#     exact GDC wording; histology groups it into ductal (IDC), lobular (ILC), mixed, and other.
#   * ER, PR and HER2 status come from the lab tests stored under the follow-ups. If any test
#     for that receptor is Positive the patient counts as Positive, otherwise Negative,
#     otherwise Equivocal. For HER2 the FISH test (which counts gene copies) is used when there
#     is one, because it settles unclear antibody (IHC) results.
#   * Receptor group combines the three: HER2+, HR+/HER2- (hormone receptor positive), or
#     triple-negative. Left empty when any of the three is missing or equivocal.
# An empty value (None / NaN) always means "not recorded".


def primary_diagnosis_record(diagnoses):
    """Return the diagnosis record of the primary tumour, or {} if there is none."""
    if not isinstance(diagnoses, list) or not diagnoses:
        return {}
    for d in diagnoses:
        if d.get("classification_of_tumor") == "primary":
            return d
    # A single record that is not marked "primary" is still the only diagnosis we have.
    return diagnoses[0] if len(diagnoses) == 1 else {}


def histology_group(diagnosis):
    """Group the detailed GDC diagnosis text into a few histology classes."""
    if not isinstance(diagnosis, str) or diagnosis == "Not Reported":
        return None
    if diagnosis == "Infiltrating duct carcinoma, NOS":
        return "Ductal (IDC)"
    if diagnosis == "Lobular carcinoma, NOS":
        return "Lobular (ILC)"
    if "duct" in diagnosis.lower() or "lobular" in diagnosis.lower():
        return "Mixed ductal/lobular or other"
    return "Other special type"


def receptor_status(follow_ups, gene, prefer_fish=False):
    """Combine all test results for one receptor gene into Positive / Negative / Equivocal."""
    results = {"IHC": [], "FISH": []}
    for fu in follow_ups if isinstance(follow_ups, list) else []:
        for t in fu.get("molecular_tests", []):
            if t.get("gene_symbol") == gene and t.get("test_result") in ("Positive", "Negative", "Equivocal"):
                results.setdefault(t.get("molecular_analysis_method"), []).append(t["test_result"])
    tests = results["FISH"] if prefer_fish and results["FISH"] else sum(results.values(), [])
    for status in ("Positive", "Negative", "Equivocal"):
        if status in tests:
            return status
    return None


def receptor_group(er, pr, her2):
    """HER2+, HR+/HER2- or Triple-negative; None when any status is missing or equivocal."""
    if any(s not in ("Positive", "Negative") for s in (er, pr, her2)):
        return None
    if her2 == "Positive":
        return "HER2+"
    if "Positive" in (er, pr):
        return "HR+/HER2-"
    return "Triple-negative"


def read_patient_labels():
    """Return one row per patient with histology and receptor labels."""
    # The clinical file is a list with one record per patient. Each record holds nested lists:
    # "diagnoses" (one entry per diagnosed tumour) and "follow_ups" (which contain the lab tests).
    with open(CLINICAL_JSON, encoding="utf-8") as f:
        cases = json.load(f)

    rows = []
    for case in cases:
        dx = primary_diagnosis_record(case.get("diagnoses"))
        er = receptor_status(case.get("follow_ups"), "ESR1")  # ESR1 = oestrogen receptor gene
        pr = receptor_status(case.get("follow_ups"), "PGR")  # PGR = progesterone receptor gene
        her2 = receptor_status(case.get("follow_ups"), "ERBB2", prefer_fish=True)  # ERBB2 = HER2
        rows.append(
            {
                "case_id": case["submitter_id"],  # the TCGA patient barcode, same as in the sample sheets
                "primary_diagnosis": dx.get("primary_diagnosis"),
                "histology": histology_group(dx.get("primary_diagnosis")),
                "er_status": er,
                "pr_status": pr,
                "her2_status": her2,
                "receptor_group": receptor_group(er, pr, her2),
            }
        )
    patient_labels = pd.DataFrame(rows).set_index("case_id")
    print(f"  {len(patient_labels):,} patients in the clinical file")
    return patient_labels


# =============================================================================================
# Step 5: PAM50 subtypes
# =============================================================================================
# PAM50 calls are not part of the GDC download. They come from
# Labels/pam50_tcga_pancan_atlas_2018.tsv (the TCGA PanCancer Atlas calls, one per patient;
# see Labels/README.md). About 114 patients have no PAM50 call; they get an empty value.


def read_pam50_calls():
    """Return one readable PAM50 name per patient, indexed by the TCGA patient barcode."""
    pam50 = pd.read_csv(PAM50_TSV, sep="\t", index_col="case_id")["pam50"].map(PAM50_NAMES)
    print(f"  {pam50.notna().sum():,} patients with a PAM50 call")
    return pam50


# =============================================================================================
# Step 6: GDC annotations
# =============================================================================================
# GDC attaches *annotations* to some cases: notes about a problem, such as "Tumor is DCIS and
# not invasive" or "Patient received neoadjuvant therapy" (treatment before the sample was
# taken, which can change the tumour's expression). They sit in an annotations.txt file next
# to some expression files. We copy them into a text column so the analysis notebooks can
# decide whether to exclude those samples.


def read_gdc_annotations(samples):
    """Return the annotation text per File ID (only files that have one)."""
    notes = {}
    for file_id, path in zip(samples["file_id"], samples["file_path"]):
        txt = (ROOT / path).parent / "annotations.txt"  # same folder as the expression file
        if txt.exists():
            a = pd.read_csv(txt, sep="\t")
            # One file can have several annotations; join them into one line of text.
            notes[file_id] = "; ".join(a["category"] + ": " + a["notes"].fillna(""))
    annotations = pd.Series(notes, name="gdc_annotation", dtype="object")
    print(f"  {len(annotations):,} files with a GDC annotation")
    return annotations


# =============================================================================================
# Step 7: the sample table (obs)
# =============================================================================================
# One row per expression file, in the same order as the rows of the matrices. The row names
# are the GDC File IDs, which are always unique.
#
# The patient labels are joined on case_id. They describe the patient's TUMOUR, so for the
# normal-tissue rows we leave them empty. That way a normal sample can never be mistaken for,
# say, a Luminal A tumour when you train a classifier.
#
# Label columns are stored as *categories* with a fixed order (for example PAM50 always in the
# order Luminal A, Luminal B, HER2-enriched, Basal-like, Normal-like), which keeps tables and
# plots tidy and saves space.


def build_obs(samples, matrices, star_summary, annotations, patient_labels, pam50):
    """Combine the sample sheet, QC numbers, annotations and labels into one sample table."""
    # Start from the sample sheet, with the File ID as row name.
    obs = samples.set_index("file_id")

    # Quality-control numbers: total reads counted on genes (the "library size") and the
    # STAR summary rows. Very small or unusual values can point to a failed sample.
    obs["total_counts"] = matrices["counts"].sum(axis=1, dtype="int64")
    obs = obs.join(star_summary)

    # GDC annotations (empty for files without one).
    obs = obs.join(annotations)

    # Patient labels (clinical + PAM50), copied to every file of that patient.
    labels = patient_labels.join(pam50)
    label_columns = list(labels.columns)
    obs = obs.join(labels, on="case_id")

    # These labels describe the tumour, so blank them for normal-tissue rows.
    obs.loc[obs["tissue_type"] == "Normal", label_columns] = None

    # Store label columns as ordered categories. The check makes sure no unexpected value is
    # silently turned into an empty value by a typo in the category list.
    orders = {
        "tissue_type": ["Tumor", "Normal"],
        "histology": ["Ductal (IDC)", "Lobular (ILC)", "Mixed ductal/lobular or other", "Other special type"],
        "er_status": ["Positive", "Negative", "Equivocal"],
        "pr_status": ["Positive", "Negative", "Equivocal"],
        "her2_status": ["Positive", "Negative", "Equivocal"],
        "receptor_group": ["HR+/HER2-", "HER2+", "Triple-negative"],
        "pam50": list(PAM50_NAMES.values()),
    }
    for column, order in orders.items():
        unexpected = set(obs[column].dropna()) - set(order)
        if unexpected:
            raise ValueError(f"Unexpected values in {column}: {unexpected}")
        obs[column] = pd.Categorical(obs[column], categories=order)
    return obs


# =============================================================================================
# Step 8: put it all together in one AnnData object
# =============================================================================================
#   X                  = raw read counts (whole numbers)
#   layers["tpm"], layers["fpkm_uq"] = the normalised values GDC computed
#   obs                = the sample table from step 7, var = the gene table from step 2
#   uns                = notes on where everything came from, saved inside the file
#
# Apart from the patients left out in step 1b, no samples or genes are filtered out here.
# Gene filtering and anything that uses the labels belong in the analysis notebooks, and must
# be done on the training data only, so the test data stays unseen.


def build_anndata(matrices, obs, genes, excluded):
    """Wrap the matrices and tables into one AnnData object."""
    return ad.AnnData(
        X=matrices["counts"],
        obs=obs,
        var=genes,
        layers={name: matrices[name] for name in MEASURES if name != "counts"},
        uns={
            "description": (
                "TCGA-BRCA bulk RNA-seq, GDC STAR gene counts (GENCODE v36). One row per expression "
                "file listed in the GDC tumour and normal sample sheets; the extra unlisted files are excluded, "
                "and so are all files of patients with more than one tumour file (see excluded_patients)."
            ),
            "excluded_patients": list(excluded),
            "matrices": {"X": f"raw read counts ({MEASURES['counts']})"}
            | {name: column for name, column in MEASURES.items() if name != "counts"},
            "label_rules": (
                "Patient-level labels, blank for normal-tissue rows. histology: primary diagnosis record. "
                "ER/PR/HER2: any Positive test wins, then Negative, then Equivocal; HER2 uses FISH when present. "
                "receptor_group blank if any receptor is missing or equivocal. "
                "pam50: TCGA PanCancer Atlas calls from Labels/."
            ),
            "built_on": date.today().isoformat(),
            "built_by": "build_anndata.py",
            "output_file": str(OUTPUT_H5AD.relative_to(ROOT)),
        },
    )


# =============================================================================================
# Steps 9 and 10: save to .h5ad, then load it back and check nothing was lost
# =============================================================================================
# .h5ad is AnnData's file format (based on HDF5, a format for large numeric arrays). The "lzf"
# compression makes the file smaller while staying fast to read.


def save_and_verify(adata):
    """Write the file, read it back, and check it matches what we built."""
    OUTPUT_H5AD.parent.mkdir(exist_ok=True)  # create the Processed/ folder if it is missing
    adata.write_h5ad(OUTPUT_H5AD, compression="lzf")
    print(f"  Saved {OUTPUT_H5AD.relative_to(ROOT)} ({OUTPUT_H5AD.stat().st_size / 1e6:,.0f} MB)")

    # Load it back exactly as later notebooks will.
    start = time.perf_counter()
    reloaded = ad.read_h5ad(OUTPUT_H5AD)  # the one line later notebooks need
    seconds = time.perf_counter() - start

    # Same shape, same sample and gene names, and same numbers as what we built?
    assert reloaded.shape == adata.shape
    assert (reloaded.obs_names == adata.obs_names).all()
    assert (reloaded.var_names == adata.var_names).all()
    assert np.array_equal(reloaded.X, adata.X)
    for name in adata.layers:
        assert np.array_equal(reloaded.layers[name], adata.layers[name])
    print(f"  Loaded back in {seconds:.1f} seconds, and it matches what we built")


# =============================================================================================
# Step 11: a short summary of what is in the dataset
# =============================================================================================
# Counts are for tumour files only (normal rows have no labels). With step 1b switched on,
# every patient has one tumour file, so file counts equal patient counts.
#
# The marker-gene table is a sanity check: if rows were mixed up somewhere, the labels would
# not match the biology. We expect ESR1 high in Luminal A/B and low in Basal-like, ERBB2
# highest in HER2-enriched, and FOXC1 and KRT5 high in Basal-like.


def print_summary(adata):
    """Print label counts for the tumour files and median marker-gene TPM per PAM50 group."""
    # Keep only the tumour rows. adata[rows] works like a filter on the whole object.
    tumours = adata[adata.obs["tissue_type"] == "Tumor"]
    print(f"  {tumours.n_obs:,} tumour files from {tumours.obs['case_id'].nunique():,} patients")

    for column in ("pam50", "histology", "receptor_group"):
        # Give empty values a visible name so they show up as their own row.
        values = tumours.obs[column].cat.add_categories("not recorded").fillna("not recorded")
        print(f"\n  {column}:")
        print(values.value_counts(sort=False).to_string())

    # Median TPM of a few marker genes in each PAM50 group, tumours with a PAM50 call only.
    with_pam50 = tumours[tumours.obs["pam50"].notna()]
    markers = with_pam50[:, with_pam50.var["gene_name"].isin(["ESR1", "ERBB2", "FOXC1", "KRT5"])]
    tpm = markers.to_df(layer="tpm").astype("float64")  # rows = files, columns = Ensembl IDs
    tpm.columns = markers.var["gene_name"]  # use the readable symbols as column names
    print("\n  Median TPM of marker genes per PAM50 group (sanity check):")
    print(tpm.groupby(with_pam50.obs["pam50"], observed=True).median().round(1).to_string())


# =============================================================================================
# Run every step in order
# =============================================================================================


def main():
    start = time.perf_counter()

    print("Step 1: sample sheets")
    sheet = read_sample_sheets()
    samples, excluded = drop_repeated_tumour_patients(sheet)
    check_files_on_disk(sheet, samples)

    print("Step 2: gene table")
    genes = read_gene_table(samples["file_path"].iloc[0])

    print("Step 3: reading expression files (the slow step)")
    matrices, star_summary = read_expression_matrices(samples, genes)

    print("Step 4: clinical labels")
    patient_labels = read_patient_labels()

    print("Step 5: PAM50 subtypes")
    pam50 = read_pam50_calls()

    print("Step 6: GDC annotations")
    annotations = read_gdc_annotations(samples)

    print("Step 7-8: building the AnnData object")
    obs = build_obs(samples, matrices, star_summary, annotations, patient_labels, pam50)
    adata = build_anndata(matrices, obs, genes, excluded)
    print(f"  {adata}")

    print("Step 9-10: saving and checking")
    save_and_verify(adata)

    print("Step 11: summary")
    print_summary(adata)

    print(f"\nDone in {time.perf_counter() - start:.0f} seconds.")


# This block runs only when the file is executed as a script (python build_anndata.py),
# not when another file imports a function from it.
if __name__ == "__main__":
    main()
