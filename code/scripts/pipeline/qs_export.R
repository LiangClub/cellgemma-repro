#!/usr/bin/env Rscript
# Export pseudobulk means + paired deltas from a .qs Seurat object.
# Memory-safe: normalises one group at a time instead of copying the full matrix.
#
# Usage:
#   Rscript qs_export.R --qs X.qs --out DIR --patient-col P_ID \
#       --group-col Group --pre Pre --post Post --celltype-col celltype \
#       [--assay RNA --layer counts --min-cells 20 --target-depth 0] \
#       [--cells-per-group 0] [--auto-pair]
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
replicates   <- as.integer(getarg("--replicates", "0"))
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
  pre_hit  <- pick("^pre|治疗前|用药前|基线|before|^0$")
  post_hit <- pick("^post|治疗后|用药后|after|^1$")
  if (length(pre_hit) == 1 && length(post_hit) == 1) {
    pre_label <- pre_hit; post_label <- post_hit
  } else {
    stop("--auto-pair 无法唯一判定前后，实际取值: ", paste(vals, collapse = " | "))
  }
  logmsg("auto-pair: pre=", pre_label, " post=", post_label)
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

key <- paste(meta[[patient_col]], meta[[group_col]], meta[[celltype_col]], sep = "\r")
idx <- split(seq_len(ncol(m)), key)
levels_k <- names(idx)
n_cells_v <- lengths(idx)
logmsg("groups: ", length(levels_k), " (min_cells ", min_cells, ")")

genes <- rownames(m)
mean_mat <- matrix(0, nrow = length(genes), ncol = length(levels_k),
                   dimnames = list(genes, levels_k))
t0 <- Sys.time()
for (i in seq_along(levels_k)) {
  cols <- idx[[levels_k[i]]]
  if (length(cols) < min_cells) next
  sub <- m[, cols, drop = FALSE]
  sf <- Matrix::colSums(sub); sf[sf <= 0] <- 1
  scale_to <- if (target_depth > 0) target_depth else 1e4
  sub <- sub %*% Matrix::Diagonal(x = scale_to / sf)
  sub@x <- log1p(sub@x)
  mean_mat[, i] <- Matrix::rowMeans(sub)
  if (i %% 25 == 0) {
    logmsg("  ", i, "/", length(levels_k), " groups, ",
           round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")
  }
}
logmsg("pseudobulk done in ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")

keep <- n_cells_v >= min_cells
mean_mat <- mean_mat[, keep, drop = FALSE]
levels_k <- levels_k[keep]; n_cells_v <- n_cells_v[keep]

parts <- do.call(rbind, strsplit(levels_k, "\r", fixed = TRUE))
groups_df <- data.frame(patient = parts[, 1], group = parts[, 2], celltype = parts[, 3],
                        n_cells = n_cells_v, stringsAsFactors = FALSE)
logmsg("kept groups: ", nrow(groups_df))

nz <- Matrix::rowSums(mean_mat != 0) > 0
mean_mat <- mean_mat[nz, , drop = FALSE]
logmsg("genes kept (non-zero): ", nrow(mean_mat))

Matrix::writeMM(Matrix::Matrix(mean_mat, sparse = TRUE), file.path(out_dir, "pseudobulk_mean.mtx"))
writeLines(rownames(mean_mat), file.path(out_dir, "genes.txt"))
write.csv(groups_df, file.path(out_dir, "groups.csv"), row.names = FALSE)

# paired deltas (post - pre) per (patient, celltype)
if (!is.null(pre_label) && !is.null(post_label)) {
  key2 <- paste(groups_df$patient, groups_df$celltype, sep = "\r")
  pre_idx <- which(groups_df$group == pre_label)
  post_idx <- which(groups_df$group == post_label)
  pre_map <- split(pre_idx, key2[pre_idx])
  post_map <- split(post_idx, key2[post_idx])
  common <- intersect(names(pre_map), names(post_map))
  logmsg("paired (patient x celltype): ", length(common))
  if (length(common) > 0) {
    pm <- sapply(common, function(k) {
      mean_mat[, post_map[[k]][1]] - mean_mat[, pre_map[[k]][1]]
    })
    pm <- as.matrix(pm)
    colnames(pm) <- paste0("pair", seq_len(ncol(pm)))
    rownames(pm) <- rownames(mean_mat)
    Matrix::writeMM(Matrix::Matrix(pm, sparse = TRUE), file.path(out_dir, "paired_delta.mtx"))
    pairs_df <- do.call(rbind, lapply(common, function(k) {
      ip <- pre_map[[k]][1]; io <- post_map[[k]][1]
      data.frame(patient = groups_df$patient[ip], celltype = groups_df$celltype[ip],
                 n_pre = groups_df$n_cells[ip], n_post = groups_df$n_cells[io],
                 stringsAsFactors = FALSE)
    }))
    write.csv(pairs_df, file.path(out_dir, "pairs.csv"), row.names = FALSE)
    logmsg("paired delta matrix: ", nrow(pm), " genes x ", ncol(pm), " pairs")
  }
}

# optional: down-sampled cell-level matrix for DE / decoder training
if (cells_per_grp > 0) {
  set.seed(0)
  sel <- unlist(lapply(idx, function(cols) {
    if (length(cols) <= cells_per_grp) cols else sample(cols, cells_per_grp)
  }))
  logmsg("exporting ", length(sel), " sampled cells")
  sub <- m[, sel, drop = FALSE]
  sf <- Matrix::colSums(sub); sf[sf <= 0] <- 1
  scale_to <- if (target_depth > 0) target_depth else 1e4
  sub <- sub %*% Matrix::Diagonal(x = scale_to / sf)
  sub@x <- log1p(sub@x)
  Matrix::writeMM(Matrix::Matrix(sub, sparse = TRUE), file.path(out_dir, "cells_sample.mtx"))
  writeLines(colnames(sub), file.path(out_dir, "cells_sample.txt"))
  meta_sel <- meta[colnames(sub), , drop = FALSE]
  write.csv(meta_sel, file.path(out_dir, "cells_sample_meta.csv"), row.names = TRUE)
}

# optional: replicate-level pseudobulk (R random folds per condition).
# Motivation: a single whole-group mean gives one noisy target per condition; R folds
# give R targets per condition, which is what the decoder protocol expects (k=3 pseudo-bulks).
if (replicates > 1) {
  set.seed(0)
  parts0 <- do.call(rbind, strsplit(levels_k, "\r", fixed = TRUE))
  rep_cols <- list(); rep_meta <- list()
  t1 <- Sys.time()
  for (k in seq_along(levels_k)) {
    cols <- idx[[levels_k[k]]]
    if (length(cols) < min_cells) next
    R <- min(replicates, max(1L, length(cols) %/% 3L))
    folds <- split(sample(cols), rep(seq_len(R), length.out = length(cols)))
    for (r in seq_len(R)) {
      fc <- folds[[r]]
      if (length(fc) < 3) next
      sub <- m[, fc, drop = FALSE]
      sf <- Matrix::colSums(sub); sf[sf <= 0] <- 1
      scale_to <- if (target_depth > 0) target_depth else 1e4
      sub <- sub %*% Matrix::Diagonal(x = scale_to / sf)
      sub@x <- log1p(sub@x)
      rep_cols[[length(rep_cols) + 1L]] <- Matrix::Matrix(Matrix::rowMeans(sub), sparse = TRUE)
      rep_meta[[length(rep_meta) + 1L]] <- data.frame(
        patient = parts0[k, 1], group = parts0[k, 2], celltype = parts0[k, 3],
        rep = r, n_cells = length(fc), stringsAsFactors = FALSE)
    }
    if (k %% 25 == 0) {
      logmsg("  replicate ", k, "/", length(levels_k), " groups, ",
             round(as.numeric(difftime(Sys.time(), t1, units = "mins")), 1), " min")
    }
  }
  if (length(rep_cols) > 0) {
    rep_mat <- do.call(cbind, rep_cols)
    rep_df <- do.call(rbind, rep_meta)
    rownames(rep_mat) <- genes
    Matrix::writeMM(rep_mat, file.path(out_dir, "pseudobulk_rep.mtx"))
    writeLines(rownames(rep_mat), file.path(out_dir, "genes_rep.txt"))
    write.csv(rep_df, file.path(out_dir, "groups_rep.csv"), row.names = FALSE)

    # rep-wise paired deltas: pair pre/post of the same patient, celltype and fold
    if (!is.null(pre_label) && !is.null(post_label)) {
      key3 <- paste(rep_df$patient, rep_df$celltype, rep_df$rep, sep = "\r")
      pr <- which(rep_df$group == pre_label)
      po <- which(rep_df$group == post_label)
      if (length(pr) > 0 && length(po) > 0) {
        jp <- match(key3[pr], key3[po])
        okp <- !is.na(jp)
        if (sum(okp) > 0) {
          ip <- pr[okp]; io <- po[jp[okp]]
          rep_delta <- rep_mat[, io, drop = FALSE] - rep_mat[, ip, drop = FALSE]
          write.csv(data.frame(patient = rep_df$patient[ip], celltype = rep_df$celltype[ip],
                               rep = rep_df$rep[ip], n_pre = rep_df$n_cells[ip],
                               n_post = rep_df$n_cells[io], stringsAsFactors = FALSE),
                    file.path(out_dir, "pairs_rep.csv"), row.names = FALSE)
          Matrix::writeMM(rep_delta, file.path(out_dir, "paired_delta_rep.mtx"))
          logmsg("rep-level pairs: ", ncol(rep_delta), " (x ", nrow(rep_delta), " genes)")
        }
      }
    }
    logmsg("replicate pseudobulk: ", ncol(rep_mat), " columns")
  }
}

logmsg("ALLDONE")
close(log_con)
