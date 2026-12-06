#!/usr/bin/env Rscript
# Build a tiny synthetic Seurat object and exercise qs_inspect.R + qs_export.R
# inside the scop image, so the real run on all_cluster.qs has no surprises.
suppressPackageStartupMessages({
  library(qs); library(Matrix); library(Seurat)
})

set.seed(0)
n_genes <- 200
genes <- sprintf("G%03d", seq_len(n_genes))
cells <- c()
meta <- list()
for (p in c("P1", "P2", "P3")) {
  for (g in c("pre", "post")) {
    for (ct in c("Tumor", "Myeloid")) {
      n <- 40
      id <- sprintf("%s_%s_%s_%d", p, g, ct, seq_len(n))
      m <- rsparsematrix(n_genes, n, density = 0.08, rand.x = function(k) round(runif(k, 0, 20)))
      m <- as(m, "CsparseMatrix")
      rownames(m) <- genes; colnames(m) <- id
      cells <- c(cells, id)
      meta[[length(meta) + 1]] <- data.frame(
        cell = id, patient = p, Group = g, celltype = ct,
        PEffect2 = ifelse(p == "P1", "responder", "nonresponder"), P_num = 3,
        stringsAsFactors = FALSE)
      if (!exists("all_m")) all_m <- m else all_m <- cbind(all_m, m)
    }
  }
}
meta <- do.call(rbind, meta); rownames(meta) <- meta$cell
obj <- CreateSeuratObject(counts = all_m, meta.data = meta, assay = "RNA")
obj$Anno <- obj$celltype
dir.create("/work/_tmp_qs", showWarnings = FALSE)
qs::qsave(obj, "/work/_tmp_qs/toy.qs")
cat("toy object:", nrow(obj), "genes x", ncol(obj), "cells\n")
