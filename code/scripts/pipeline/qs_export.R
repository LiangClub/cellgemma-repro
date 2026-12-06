#!/usr/bin/env Rscript
# Export pseudobulk means + paired deltas from a .qs Seurat object.
# All computation happens inside the container; nothing is written back to the qs file.
#
# Usage:
#   Rscript qs_export.R --qs X.qs --out DIR \
#       --patient-col Patient --group-col Group --pre pre --post post \
#       --celltype-col celltype --assay RNA --layer counts \
#       --min-cells 20 --target-depth 0 [--cells-per-group 0]
suppressPackageStartupMessages({
  library(qs); library(Matrix)
})

args <- commandArgs(trailingOnly = TRUE)
getarg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) return(default)
  args[[i + 1]]
}
qs_path      <- getarg("--qs")
out_dir      <- getarg("--out", "pseudobulk")
patient_col  <- getarg("--patient-col")
group_col    <- getarg("--group-col", "Group")
pre_label    <- getarg("--pre")
post_label   <- getarg("--post")
celltype_col <- getarg("--celltype-col", "celltype")
assay        <- getarg("--assay", "RNA")
layer        <- getarg("--layer", "counts")
min_cells    <- as.integer(getarg("--min-cells", "20"))
target_depth <- as.numeric(getarg("--target-depth", "0"))
cells_per_grp<- as.integer(getarg("--cells-per-group", "0"))
auto_pair    <- "--auto-pair" %in% args

if (is.null(qs_path) || is.null(patient_col)) stop("--qs and --patient-col are required")

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
log_con <- file(file.path(out_dir, "export.log"), open = "wt")
logmsg <- function(...) {
  msg <- paste0(format(Sys.time(), "%H:%M:%S"), " ", paste0(..., collapse = ""))
  cat(msg, "\n"); cat(msg, "\n", file = log_con); flush(log_con)
}

logmsg("reading ", qs_path)
obj <- qs::qread(qs_path)
if (!inherits(obj, "Seurat")) stop("object is not a Seurat object")
if (auto_pair) {
  vals <- unique(as.character(obj@meta.data[[group_col]]))
  vals <- vals[!is.na(vals)]
  pick <- function(pat) vals[grepl(pat, vals, ignore.case = TRUE)]
  pre_hit <- pick("^pre|治疗前|用药前|基线|before|^0$")
  post_hit <- pick("^post|治疗后|用药后|after|^1$")
  if (length(pre_hit) == 1 && length(post_hit) == 1) {
    pre_label <- pre_hit; post_label <- post_hit
  } else {
    stop("--auto-pair 无法唯一判定前后，实际取值: ", paste(vals, collapse = " | "))
  }
  message("auto-pair: pre=", pre_label, " post=", post_label)
}
meta <- obj@meta.data

for (cn in c(patient_col, group_col, celltype_col)) {
  if (!cn %in% colnames(meta)) stop("meta column not found: ", cn)
}
logmsg("cells: ", nrow(meta))

m <- SeuratObject::LayerData(obj, assay = assay, layer = layer)
if (is.null(m)) stop("layer not found: ", layer)
m <- as(m, "CsparseMatrix")
logmsg("matrix: ", nrow(m), " genes x ", ncol(m), " cells")

meta <- meta[colnames(m), , drop = FALSE]
ok <- !is.na(meta[[patient_col]]) & !is.na(meta[[group_col]]) & !is.na(meta[[celltype_col]])
if (sum(ok) < ncol(m)) logmsg("dropping ", ncol(m) - sum(ok), " cells with NA grouping")
m <- m[, ok, drop = FALSE]; meta <- meta[ok, , drop = FALSE]

sf <- Matrix::colSums(m)
sf[sf <= 0] <- 1
if (target_depth > 0) {
  norm <- m %*% Matrix::Diagonal(x = target_depth / sf)
  norm@x <- log1p(norm@x)
} else {
  norm <- m %*% Matrix::Diagonal(x = 1e4 / sf)
  norm@x <- log1p(norm@x)
}
logmsg("normalised (", if (target_depth > 0) paste0("depth ", target_depth) else "CP10K", " + log1p)")

key <- paste(meta[[patient_col]], meta[[group_col]], meta[[celltype_col]], sep = "\r")
levels_k <- sort(unique(key))
logmsg("groups: ", length(levels_k))

genes <- rownames(norm)
mean_mat <- matrix(0, nrow = length(genes), ncol = length(levels_k),
                   dimnames = list(genes, levels_k))
n_cells_v <- integer(length(levels_k))
idx <- split(seq_len(ncol(norm)), key)
t0 <- Sys.time()
for (i in seq_along(levels_k)) {
  k <- levels_k[[i]]
  cols <- idx[[k]]
  n_cells_v[[i]] <- length(cols)
  if (length(cols) < min_cells) next
  if (length(cols) == 1) {
    mean_mat[, i] <- as.numeric(norm[, cols])
  } else {
    mean_mat[, i] <- Matrix::rowMeans(norm[, cols, drop = FALSE])
  }
  if (i %% 50 == 0) logmsg("  ", i, "/", length(levels_k), " groups")
}
logmsg("pseudobulk done in ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")

keep <- n_cells_v >= min_cells
mean_mat <- mean_mat[, keep, drop = FALSE]
levels_k <- levels_k[keep]; n_cells_v <- n_cells_v[keep]

parts <- do.call(rbind, strsplit(levels_k, "\r", fixed = TRUE))
groups_df <- data.frame(patient = parts[, 1], group = parts[, 2], celltype = parts[, 3],
                        n_cells = n_cells_v, stringsAsFactors = FALSE)
logmsg("kept groups: ", nrow(groups_df), " (min_cells ", min_cells, ")")

# drop all-zero genes (absent in this cohort)
nz <- Matrix::rowSums(mean_mat != 0) > 0
mean_mat <- mean_mat[nz, , drop = FALSE]
logmsg("genes kept (non-zero): ", nrow(mean_mat))

Matrix::writeMM(Matrix::Matrix(mean_mat, sparse = TRUE), file.path(out_dir, "pseudobulk_mean.mtx"))
writeLines(rownames(mean_mat), file.path(out_dir, "genes.txt"))
write.csv(groups_df, file.path(out_dir, "groups.csv"), row.names = FALSE)

# paired deltas (post - pre) per (patient, celltype)
paired_rows <- list(); paired_mat <- list()
if (!is.null(pre_label) && !is.null(post_label)) {
  key2 <- paste(groups_df$patient, groups_df$celltype, sep = "\r")
  pre_idx <- which(groups_df$group == pre_label)
  post_idx <- which(groups_df$group == post_label)
  pre_map <- split(pre_idx, key2[pre_idx])
  post_map <- split(post_idx, key2[post_idx])
  common <- intersect(names(pre_map), names(post_map))
  logmsg("paired (patient x celltype): ", length(common))
  for (k in common) {
    i_pre <- pre_map[[k]][1]; i_post <- post_map[[k]][1]
    d <- mean_mat[, i_post] - mean_mat[, i_pre]
    paired_mat[[length(paired_mat) + 1]] <- d
    paired_rows[[length(paired_rows) + 1]] <- data.frame(
      patient = groups_df$patient[i_pre], celltype = groups_df$celltype[i_pre],
      n_pre = groups_df$n_cells[i_pre], n_post = groups_df$n_cells[i_post],
      stringsAsFactors = FALSE)
  }
  if (length(paired_mat) > 0) {
    pm <- do.call(cbind, paired_mat)
    colnames(pm) <- paste0("pair", seq_len(ncol(pm)))
    rownames(pm) <- rownames(mean_mat)
    Matrix::writeMM(Matrix::Matrix(pm, sparse = TRUE), file.path(out_dir, "paired_delta.mtx"))
    write.csv(do.call(rbind, paired_rows), file.path(out_dir, "pairs.csv"), row.names = FALSE)
    logmsg("paired delta matrix: ", nrow(pm), " genes x ", ncol(pm), " pairs")
  }
}

# optional: down-sampled cell-level matrix for DE
if (cells_per_grp > 0) {
  set.seed(0)
  sel <- unlist(lapply(idx, function(cols) {
    if (length(cols) <= cells_per_grp) cols else sample(cols, cells_per_grp)
  }))
  logmsg("exporting ", length(sel), " sampled cells")
  sub <- norm[, sel, drop = FALSE]
  Matrix::writeMM(Matrix::Matrix(sub, sparse = TRUE), file.path(out_dir, "cells_sample.mtx"))
  writeLines(colnames(sub), file.path(out_dir, "cells_sample.txt"))
  write.csv(meta[sel, , drop = FALSE], file.path(out_dir, "cells_sample_meta.csv"), row.names = TRUE)
}

logmsg("ALLDONE")
close(log_con)
