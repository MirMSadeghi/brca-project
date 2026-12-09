# 
This undergraduate computer science and bioinformatics project aims to compare machine-learning models on high-dimensional bulk RNA-seq data to predict PAM50 subtypes as well as IDC vs ILC histology.

The raw data has been proccessed into an anndata file available at Proccessed/

This is a learning project so the main goal is for me to learn the ML techniques and algorithms as well as working with the data. So every step and block of code should be commented and explained in a tutorial-like manner.

New notebooks should use marimo and use the marimo's UI tools if possible.

Marimo naming convention: every meaningful variable (tables, masks, subsets, results such as `tumour_obs`, `genes`, `patients`) gets a unique global name so it can be used from any cell; only loop counters and throwaway temporaries (`_i`, `_path`, `_table` inside a loop, `_start` for a timer) start with `_`. Names inside a function body are already local and need no `_`.


Selected genes via feature_selection are in Processed/limma_genes.csv
