# duddrop -- R interface to the Python implementation, via reticulate.
#
# The R layer pulls the pieces out of a Seurat object, hands them to Python, and
# writes the results back into meta.data. All statistics live in Python so there
# is one implementation to maintain and test.
#
#   library(reticulate); source("R/duddrop.R")
#   dd_use_python("~/.conda/envs/jupyter_env/bin/python")   # optional
#   seurat <- dd_score(seurat, cellbender_dir = "…/cellbender")
#   table(seurat$duddrop_call)
#   clean <- dd_filter(seurat)

.dd_env <- new.env(parent = emptyenv())

#' Point reticulate at an interpreter that has duddrop installed.
#' @param python path to the python binary, or NULL for reticulate's default
#' @param required passed to reticulate::use_python
dd_use_python <- function(python = NULL, required = TRUE) {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("install.packages('reticulate')")
  }
  if (!is.null(python)) {
    reticulate::use_python(python, required = required)
    .dd_env$python <- python
  }
  invisible(TRUE)
}

#' The interpreter to use for subprocess work.
dd_python <- function() {
  if (!is.null(.dd_env$python)) return(.dd_env$python)
  cfg <- try(reticulate::py_config(), silent = TRUE)
  if (!inherits(cfg, "try-error") && nzchar(cfg$python)) return(cfg$python)
  "python3"
}

#' Read CellBender outputs, in a clean interpreter if this one cannot.
#'
#' R sessions often preload an HDF5 library that makes h5py fail to import
#' inside the R process ("undefined symbol: H5Pget_fapl_direct"). When that
#' happens we run the extraction as a subprocess instead of failing, so the
#' caller never has to care.
#'
#' @param cellbender_dir CellBender run directory
#' @param barcodes cell barcodes, in the order results should come back
#' @return data.frame of CellBender outputs, one row per barcode
dd_cellbender_table <- function(cellbender_dir, barcodes) {
  mod <- dd_module()
  if (reticulate::py_module_available("h5py")) {
    return(as.data.frame(mod$read_cellbender(cellbender_dir, as.list(as.character(barcodes)))))
  }
  message("duddrop: h5py is unusable inside this R session; ",
          "reading CellBender in a subprocess instead.")
  bc_file <- tempfile(fileext = ".txt")
  out_file <- tempfile(fileext = ".csv")
  on.exit(unlink(c(bc_file, out_file)), add = TRUE)
  writeLines(as.character(barcodes), bc_file)
  status <- system2(
    dd_python(),
    c("-m", "duddrop", "cellbender",
      "--cellbender-dir", shQuote(cellbender_dir),
      "--barcodes", shQuote(bc_file),
      "--output", shQuote(out_file)),
    stdout = TRUE, stderr = TRUE
  )
  if (!file.exists(out_file)) {
    stop("CellBender extraction subprocess failed:\n", paste(status, collapse = "\n"))
  }
  table <- utils::read.csv(out_file)
  rownames(table) <- table$barcode
  table$barcode <- NULL
  table
}

#' Import the python module, with an actionable error if it is missing.
dd_module <- function() {
  if (!is.null(.dd_env$mod)) return(.dd_env$mod)
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("install.packages('reticulate')")
  }
  ok <- reticulate::py_module_available("duddrop")
  if (!ok) {
    # allow running straight from a checkout without installing
    for (cand in c(file.path(getwd(), "src"), file.path(dirname(getwd()), "src"))) {
      if (dir.exists(file.path(cand, "duddrop"))) {
        reticulate::py_run_string(sprintf("import sys; sys.path.insert(0, %s)",
                                          shQuote(cand)))
        ok <- reticulate::py_module_available("duddrop")
        break
      }
    }
  }
  if (!ok) {
    stop("python module 'duddrop' not found.\n",
         "  pip install -e /n/data1/hms/scrb/chen/lab/bco/packages/duddrop\n",
         "  or run R from the package root so src/ is discoverable,\n",
         "  or call dd_use_python('/path/to/python') first.")
  }
  .dd_env$mod <- reticulate::import("duddrop", convert = TRUE)
  .dd_env$mod
}

#' Extract an embedding from a Seurat object as a plain matrix.
#' @param dims number of dimensions to keep
#' @param cells cells to extract, in the exact order expected by meta.data
dd_embedding <- function(seurat, reduction, dims = 30L, cells = NULL) {
  if (is.null(reduction) || !nzchar(reduction)) return(NULL)
  if (!reduction %in% names(seurat@reductions)) return(NULL)
  e <- Seurat::Embeddings(seurat, reduction = reduction)
  if (!is.null(cells)) {
    missing <- setdiff(cells, rownames(e))
    if (length(missing)) {
      stop("reduction '", reduction, "' is missing ", length(missing),
           " cells present in meta.data")
    }
    e <- e[cells, , drop = FALSE]
  }
  as.data.frame(e[, seq_len(min(dims, ncol(e))), drop = FALSE])
}

#' Score cells and flag the worst fraction of them.
#'
#' @param seurat         Seurat object
#' @param cellbender_dir CellBender run directory for this sample
#' @param rna_reduction  reduction holding the RNA PCA
#' @param mcg_reduction  reduction holding the mCG PCA
#' @param weight_cols    meta.data columns holding WNN modality weights; when
#'   absent the two modalities are weighted equally
#' @param fraction       fraction of scorable cells to flag
#' @param k              neighbours used for the local deviations
#' @param dims           PCs to use from each reduction
#' @param add            write results into meta.data (TRUE) or just return them
#' @return the Seurat object with duddrop_* columns, or a data.frame if add=FALSE
dd_score <- function(seurat,
                     cellbender_dir,
                     rna_reduction = "rna_pca",
                     mcg_reduction = "mcg_pca",
                     weight_cols = c("RNA.weight", "mcg.weight"),
                     fraction = 0.05,
                     k = 20L, dims = 30L,
                     add = TRUE) {
  mod <- dd_module()
  md <- seurat@meta.data
  cells <- rownames(md)

  if (!dir.exists(cellbender_dir)) {
    stop("cellbender_dir does not exist: ", cellbender_dir)
  }

  rna <- dd_embedding(seurat, rna_reduction, dims, cells)
  if (is.null(rna) && "pca" %in% names(seurat@reductions)) {
    rna <- dd_embedding(seurat, "pca", dims, cells)
  }
  mcg <- dd_embedding(seurat, mcg_reduction, dims, cells)
  if (is.null(rna) || is.null(mcg)) {
    stop("duddrop needs both an RNA and an mCG reduction; looked for '",
         rna_reduction, "' and '", mcg_reduction, "'")
  }

  needed <- c("txs", "txs_pct_mt")
  have_derived <- all(c("nuclear_frags", "frags_pct_mt") %in% colnames(md))
  have_source <- all(c("frags", "frags_chrM") %in% colnames(md))
  if (!have_derived && !have_source) {
    stop("meta.data needs either (nuclear_frags, frags_pct_mt) or ",
         "(frags, frags_chrM) so they can be derived")
  }
  missing <- setdiff(needed, colnames(md))
  if (length(missing)) {
    stop("meta.data is missing required columns: ", paste(missing, collapse = ", "))
  }
  keep <- intersect(c("txs", "txs_pct_mt", "nuclear_frags", "frags_pct_mt",
                      "frags", "frags_chrM"), colnames(md))
  meta <- md[, keep, drop = FALSE]

  weights <- NULL
  if (!is.null(weight_cols) && all(weight_cols %in% colnames(md))) {
    weights <- md[, weight_cols, drop = FALSE]
    colnames(weights) <- c("rna.weight", "mcg.weight")
  }

  cb <- dd_cellbender_table(cellbender_dir, cells)
  res <- mod$run(metadata = meta, rna_pcs = rna, mcg_pcs = mcg,
                 cellbender = cb, modality_weights = weights,
                 fraction = fraction, k = as.integer(k))

  decisions <- as.data.frame(res$decisions)
  rownames(decisions) <- cells
  s <- res$summary
  message(sprintf(
    "duddrop: flagged %d of %d cells (%.1f%%); %d unscorable; shift: %s",
    s$n_dropped, s$n_cells, 100 * s$n_dropped / max(s$n_cells, 1),
    s$n_unscorable,
    if (!is.null(s$shift)) s$shift$verdict else "not checked"))
  if (!is.null(s$shift) && s$shift$n_features_flagged > 0) {
    warning("duddrop: ", s$shift$n_features_flagged,
            " predictor(s) shifted from the training distribution (",
            paste(utils::head(s$shift$flagged_features, 5), collapse = ", "),
            "). The shipped model was fitted on xBO350 only; treat the ranking ",
            "as provisional on this sample.")
  }

  if (!add) {
    attr(decisions, "shift") <- as.data.frame(res$shift)
    attr(decisions, "summary") <- s
    return(decisions)
  }
  Seurat::AddMetaData(seurat, metadata = decisions)
}

#' Drop the flagged cells.
dd_filter <- function(seurat, call_col = "duddrop_call") {
  if (!call_col %in% colnames(seurat@meta.data)) {
    stop("run dd_score() first")
  }
  keep <- colnames(seurat)[!as.logical(seurat@meta.data[[call_col]])]
  subset(seurat, cells = keep)
}

#' Per-feature comparison of this sample against the training distribution.
#' Returns a data.frame; inspect it before trusting the ranking on new data.
dd_shift <- function(seurat, cellbender_dir, ...) {
  res <- dd_score(seurat, cellbender_dir, add = FALSE, ...)
  attr(res, "shift")
}

#' What the shipped model was trained on, and what it has been validated on.
dd_provenance <- function() {
  as.list(dd_module()$TRAINING_PROVENANCE)
}
