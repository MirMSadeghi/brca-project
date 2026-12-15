import anndata as ad
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow


PROJECT_ROOT = "/Users/mahdyar/uniproject/uniproject-code"
DATA_FILE = PROJECT_ROOT + "/Processed/tcga_brca.h5ad"

adata = ad.read_h5ad(DATA_FILE)

# load same split as in feature_selection.py
cohort_adata = adata[
    (adata.obs["pam50"].notnull()) & (adata.obs["tissue_type"] == "Tumor")
]

train_ids, test_ids = train_test_split(
    # .to_numpy() turns the sample names into a plain NumPy array. With pandas 3
    # + pyarrow, obs_names is an Arrow-backed string Index, and train_test_split
    # crashes when it tries to pick rows out of it by integer position.
    cohort_adata.obs_names.to_numpy(),
    test_size=0.2,
    stratify=cohort_adata.obs["pam50"],
    random_state=42,
)

# --- Build the model inputs: X_train (features) and y_train (labels) ---

# Keep only the training samples. .copy() makes an independent AnnData object
# instead of a "view" that still points back into cohort_adata.
train_adata = cohort_adata[train_ids].copy()

# Load the genes chosen in feature_selection.py. The "limma50" column is a
# True/False flag marking the top genes, so we keep only the flagged rows and
# take their Ensembl IDs, which match the gene names in adata.var_names.
LIMMA_GENES_FILE = PROJECT_ROOT + "/Processed/limma_genes.csv"
limma_genes = pd.read_csv(LIMMA_GENES_FILE)
selected_gene_ids = limma_genes.loc[limma_genes["limma50"], "gene_id"].tolist()

# X_train: one row per training sample, one column per selected gene.
# train_adata[:, selected_gene_ids] keeps only the selected gene columns, and
# .layers["tpm"] reads their TPM values. TPM is very skewed (a few genes are
# enormous), so we use log2(TPM + 1): the log squashes the large values, and
# the +1 keeps genes with TPM = 0 at 0 instead of minus infinity.
X_train = np.log2(train_adata[:, selected_gene_ids].layers["tpm"] + 1)

# y_train: the answer for each row of X_train, i.e. the sample's PAM50 subtype.
# The rows of train_adata.obs are in the same order as the rows of X_train,
# so label i belongs to sample i.
# The pam50 column is stored as a pandas "Categorical" (a compact type for
# columns with only a few distinct values). .astype(str).to_numpy() turns it
# into a plain NumPy array of strings: MLflow's dataset logging cannot read a
# Categorical, while scikit-learn is happy with either.
y_train = train_adata.obs["pam50"].astype(str).to_numpy()

# Define the model hyperparameters
params = {
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": 8888,
}

# --- Tell MLflow where to store things ---

# MLflow keeps two kinds of data:
#   1. the "tracking" data: runs, parameters and metrics. These go into the
#      SQLite database file mlflow.db.
#   2. "artifacts": files such as the saved model. These go into a folder.
# Each experiment remembers its own artifact folder. The "Default" experiment
# in mlflow.db was created by `mlflow server`, so its artifacts only work while
# that server is running. Instead we use our own experiment that saves its
# artifacts in the local folder mlartifacts/, so the script works whether or
# not the server is running, and `mlflow ui` can still show the results.
mlflow.set_tracking_uri("sqlite:///" + PROJECT_ROOT + "/mlflow.db")

EXPERIMENT_NAME = "pam50-logistic-regression"
if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
    # Only create it the first time; later runs reuse the same experiment.
    mlflow.create_experiment(
        EXPERIMENT_NAME,
        artifact_location="file://" + PROJECT_ROOT + "/mlartifacts",
    )
# Every run started from now on is filed under this experiment.
mlflow.set_experiment(EXPERIMENT_NAME)

# Enable autologging for scikit-learn
mlflow.sklearn.autolog()

# Just train the model normally
lr = LogisticRegression(**params)
lr.fit(X_train, y_train)
