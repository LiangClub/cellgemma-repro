#!/usr/bin/env Rscript
# One-pass group means for (patient x subcluster x timepoint) from a Seurat .qs object.
#
# Avoids the per-group re-read that OOM-killed qs_export.R on 2,986 subcluster groups:
# the counts matrix is read once, normalised, and multiplied by a sparse group-indicator
# matrix, so peak memory is ~one sparse copy plus the (genes x groups) result.
#
# Usage (inside the scop image):
#   Rscript qs_group_means.R <all_cluster.qs> <out_dir> [min_cells]

suppressPackageStartupMessages({
  library(qs)
  library(Matrix)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: qs_group_means.R <qs> <out_dir> [min_cells]")
qs_path <- args[[1]]
out_dir <- args[[2]]
min_cells <- if (length(args) >= 3) as.integer(args[[3]]) else 20L

message("[1/5] reading ", qs_path)
t0 <- Sys.time()
obj <- qread(qs_path)
md <- obj@meta.data
counts <- LayerData(obj[["RNA"]], layer = "counts")
message(sprintf("  %d genes x %d cells (%.1f min)", nrow(counts), ncol(counts),
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))

message("[2/5] library-size normalisation + log1p")
lib <- Matrix::colSums(counts)
lib[lib == 0] <- 1
norm <- counts %*% Diagonal(x = 1e4 / lib)
norm@x <- log1p(norm@x)
rm(counts); gc()

message("[3/5] group indicator")
grp <- paste(md$P_ID, md$Anno, md$Group, sep = "|")
M <- sparse.model.matrix(~ 0 + factor(grp))
colnames(M) <- sub("^factor\\(grp\\)", "", colnames(M))
cnt <- Matrix::colSums(M)
keep <- cnt >= min_cells
message(sprintf("  %d groups, %d kept (>= %d cells)", ncol(M), sum(keep), min_cells))

message("[4/5] group means")
sums <- norm %*% M[, keep, drop = FALSE]
means <- sums / rep(cnt[keep], each = nrow(sums))
rm(norm, sums, M); gc()

message("[5/5] writing ", out_dir)
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
writeMM(means, file.path(out_dir, "pseudobulk_mean.mtx"))
writeLines(rownames(means), file.path(out_dir, "genes.txt"))
parts <- strsplit(colnames(means), "\\|", fixed = FALSE)
groups <- data.frame(
  patient = vapply(parts, `[`, character(1), 1),
  celltype = vapply(parts, `[`, character(1), 2),
  group = vapply(parts, `[`, character(1), 3),
  n = as.integer(cnt[keep]),
  stringsAsFactors = FALSE
)
write.csv(groups, file.path(out_dir, "groups.csv"), row.names = FALSE)
message(sprintf("[done] %d genes x %d groups in %.1f min", nrow(means), ncol(means),
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))
