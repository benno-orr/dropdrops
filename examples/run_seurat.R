# Run duddrop on a Seurat object.
#
#   Rscript examples/run_seurat.R /path/to/object.qs /path/to/cellbender

suppressPackageStartupMessages({
  library(Seurat)
  library(reticulate)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L) {
  stop("usage: run_seurat.R <seurat.qs> <cellbender_dir> [fraction]")
}
object_path <- args[[1]]
cellbender_dir <- args[[2]]
fraction <- if (length(args) >= 3L) as.numeric(args[[3]]) else 0.05

# Resolve R/duddrop.R relative to this script, however it was invoked.
this_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
package_root <- if (length(this_file)) {
  dirname(dirname(normalizePath(this_file[[1]])))
} else {
  "/n/data1/hms/scrb/chen/lab/bco/packages/duddrop"
}
source(file.path(package_root, "R", "duddrop.R"))

# Point reticulate at an interpreter that has duddrop installed.
dd_use_python("/home/beo703/.conda/envs/jupyter_env/bin/python")

seurat <- qs::qread(object_path)

seurat <- dd_score(
  seurat,
  cellbender_dir = cellbender_dir,
  rna_reduction  = "rna_pca",
  mcg_reduction  = "mcg_pca",
  fraction       = fraction
)

print(table(seurat$duddrop_call, useNA = "ifany"))

# What the shipped model was trained on -- read this before trusting the calls
# on a sample that is not adult mouse brain slide-tags multiome.
str(dd_provenance())

clean <- dd_filter(seurat)
message(sprintf("kept %d of %d cells", ncol(clean), ncol(seurat)))
