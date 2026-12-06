#!/usr/bin/env Rscript
# Inspect a .qs Seurat object without modifying it.
# Usage:
#   Rscript qs_inspect.R --qs /work/data/raw/zuominglei/all_cluster.qs --out /work/projects/zuominglei/qc
suppressPackageStartupMessages({
  library(qs); library(Matrix)
})

args <- commandArgs(trailingOnly = TRUE)
getarg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) return(default)
  args[[i + 1]]
}
qs_path <- getarg("--qs")
out_dir <- getarg("--out", "qc")
if (is.null(qs_path)) stop("--qs is required")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cat("[1/5] reading", qs_path, "\n")
t0 <- Sys.time()
obj <- qs::qread(qs_path)
cat("      read in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2), "min\n")

sink(file.path(out_dir, "00_structure.txt"))
cat("class:", paste(class(obj), collapse = ", "), "\n")
cat("dim:", paste(dim(obj), collapse = " x "), "\n")
if (inherits(obj, "Seurat")) {
  cat("assays:", paste(SeuratObject::Assays(obj), collapse = ", "), "\n")
  for (a in SeuratObject::Assays(obj)) {
    cat("  assay", a, "layers:", paste(SeuratObject::Layers(obj[[a]]), collapse = ", "), "\n")
  }
  cat("reductions:", paste(SeuratObject::Reductions(obj), collapse = ", "), "\n")
  cat("meta columns:", paste(colnames(obj@meta.data), collapse = ", "), "\n")
  cat("default assay:", SeuratObject::DefaultAssay(obj), "\n")
  cat("project:", obj@project.name, "\n")
}
sink()

meta <- obj@meta.data
cat("[2/5] metadata:", nrow(meta), "cells x", ncol(meta), "cols\n")
write.csv(utils::head(meta, 20), file.path(out_dir, "01_metadata_head.csv"), row.names = TRUE)
utils::write.table(meta, gzfile(file.path(out_dir, "02_metadata.csv.gz")),
                   sep = ",", quote = TRUE, row.names = TRUE)

# candidate grouping columns: low-cardinality, string/factor
sink(file.path(out_dir, "03_columns.txt"))
cat(sprintf("%-28s %-10s %8s  %s\n", "column", "class", "n_unique", "examples"))
for (cn in colnames(meta)) {
  v <- meta[[cn]]
  nu <- length(unique(v))
  if (nu > 5000) next
  ex <- paste(utils::head(unique(as.character(v)), 5), collapse = " | ")
  cat(sprintf("%-28s %-10s %8d  %s\n", cn, class(v)[1], nu, substr(ex, 1, 120)))
}
sink()

if (inherits(obj, "Seurat")) {
  cat("[3/5] assay summaries\n")
  sink(file.path(out_dir, "04_assays.txt"))
  for (a in SeuratObject::Assays(obj)) {
    m <- SeuratObject::LayerData(obj, assay = a, layer = "counts")
    if (is.null(m)) m <- SeuratObject::LayerData(obj, assay = a, layer = "data")
    cat("assay:", a, " dim:", paste(dim(m), collapse = " x "), " class:", class(m)[1], "\n")
    if (inherits(m, "dgCMatrix") || inherits(m, "dgTMatrix")) {
      cat("  nnz:", length(m@x), " density:", round(length(m@x) / prod(dim(m)), 4), "\n")
      cat("  value range:", paste(round(range(m@x), 3), collapse = " .. "), "\n")
    }
    cat("  genes head:", paste(utils::head(rownames(m), 8), collapse = ", "), "\n")
    cat("  cells head:", paste(utils::head(colnames(m), 4), collapse = ", "), "\n")
  }
  sink()
}

cat("[4/5] top celltype-like columns cross tabs\n")
sink(file.path(out_dir, "05_crosstabs.txt"))
for (cn in colnames(meta)) {
  v <- meta[[cn]]
  if (length(unique(v)) > 200 || length(unique(v)) < 2) next
  cat("==", cn, " (", length(unique(v)), "levels )\n", sep = "")
  print(utils::head(sort(table(v), decreasing = TRUE), 20))
  cat("\n")
}
sink()

cat("[5/5] done ->", out_dir, "\n")
