#!/usr/bin/env Rscript
# 论文 M.2.2 的 micro-pseudobulk：条件内 PCA(50) → balanced k-means（每簇 k 个细胞）
# → 簇内 raw counts 求和 → 按目标深度归一化 → log1p。
#
# 与 qs_export.R 的区别：
#   1. 一个条件产出 M = floor(N_cells / k) 条 micro-pseudobulk，而不是一条均值；
#   2. 聚类在 PCA 空间做（论文式 M.11 的 balanced k-means），不是随机切分；
#   3. 目标深度默认取该数据集内所有细胞 library size 的中位数（论文对每个数据集
#      单独给值；我们的临床队列原文未列表，用中位数并在日志里注明）。
#
# 用法（212 的 scop 镜像内）：
#   Rscript code/scripts/pipeline/qs_micro_pseudobulk.R \
#     --qs data/raw/zuominglei/all_cluster.qs \
#     --out data/curated/zuominglei/micro_pb \
#     --k 3 --celltype-col celltype --min-cells 20 \
#     --patients P01,P03,P04,P05,P06,P08,P09,P10,P11,P12,P13,P14,P15,P16,P17,P18,P19,P20

suppressPackageStartupMessages({
  library(Matrix)
  library(qs)
  library(Seurat)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default = NULL) {
  i <- match(paste0("--", name), args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop(paste("缺少参数值:", name))
  args[[i + 1]]
}

qs_path    <- get_arg("qs")
out_dir    <- get_arg("out")
k_cells    <- as.integer(get_arg("k", "3"))
ct_col     <- get_arg("celltype-col", "celltype")
min_cells  <- as.integer(get_arg("min-cells", "20"))
depth_arg  <- get_arg("target-depth", "")
patients_s <- get_arg("patients", "")
groups_s  <- get_arg("groups", "")
pcs_n      <- as.integer(get_arg("pcs", "50"))
set.seed(0)

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
log_file <- file.path(out_dir, "micro_pb.log")
logmsg <- function(...) {
  line <- paste0(format(Sys.time(), "%H:%M:%S"), " ", sprintf(...))
  cat(line, "\n", file = log_file, append = TRUE)
  cat(line, "\n")
}

logmsg("读取 %s", qs_path)
obj <- qread(qs_path)
md <- obj@meta.data
logmsg("细胞 %d，元数据列：%s", ncol(obj), paste(colnames(md), collapse = ","))

stopifnot("P_ID" %in% colnames(md), "Group" %in% colnames(md), ct_col %in% colnames(md))
counts <- LayerData(obj, assay = "RNA", layer = "counts")
logmsg("counts: %d x %d (sparse=%s)", nrow(counts), ncol(counts), inherits(counts, "sparseMatrix"))

patients <- if (nzchar(patients_s)) strsplit(patients_s, ",")[[1]] else unique(md$P_ID)
libsize <- Matrix::colSums(counts)
target_depth <- if (nzchar(depth_arg)) as.numeric(depth_arg) else stats::median(libsize)
logmsg("目标深度 = %.0f（%s），k=%d，min-cells=%d，PC=%d",
       target_depth, if (nzchar(depth_arg)) "命令行指定" else "数据集中位 library size",
       k_cells, min_cells, pcs_n)

# 一个条件 = P_ID × Group × celltype
keys <- paste(md$P_ID, md$Group, md[[ct_col]], sep = "||")
keep_key <- md$P_ID %in% patients
if (nzchar(groups_s)) keep_key <- keep_key & md$Group %in% strsplit(groups_s, ",")[[1]]
keys <- keys[keep_key]
idx_by_key <- split(seq_len(ncol(counts))[keep_key], keys)
logmsg("条件数 %d（病人 %d 个）", length(idx_by_key), length(patients))

# 逐条件聚类 + 求和
mat_list <- list(); meta_rows <- list(); skipped <- 0L; done <- 0L
t0 <- Sys.time()
for (key in names(idx_by_key)) {
  cols <- idx_by_key[[key]]
  if (length(cols) < max(min_cells, k_cells)) { skipped <- skipped + 1L; next }
  X <- counts[, cols, drop = FALSE]
  # 文库归一化 + log1p 仅用于聚类（论文：PCA 在标准化后的细胞上做）
  lib <- pmax(Matrix::colSums(X), 1)
  Xn <- X %*% Matrix::Diagonal(x = 1e4 / lib)
  Xn@x <- log1p(Xn@x)
  Z <- tryCatch({
    if (min(ncol(Xn), nrow(Xn)) - 1 < pcs_n) {
      as.matrix(t(Xn))   # 细胞太少，退化用全基因（行=细胞）
    } else {
      # PCA 空间里的细胞坐标：A = t(Xn)（细胞 x 基因），取左奇异向量 u
      sv <- irlba::irlba(Matrix::t(Xn), nv = pcs_n, nu = pcs_n)
      sv$u
    }
  }, error = function(e) { logmsg("PCA 失败 %s: %s", key, conditionMessage(e)); NULL })
  if (is.null(Z)) { skipped <- skipped + 1L; next }
  n_cells <- ncol(X)
  n_clusters <- max(1L, n_cells %/% k_cells)
  set.seed(0)
  km <- tryCatch(stats::kmeans(Z, centers = n_clusters, iter.max = 100, nstart = 1),
                 error = function(e) NULL)
  if (is.null(km)) { skipped <- skipped + 1L; next }
  # 论文用线性指派保证每簇恰好 k 个细胞；这里用「到中心的距离排序取 k 个」逼近，
  # 已被 docs/63 标注为与原文的已知近似。
  assign <- integer(n_cells)
  next_id <- 1L
  for (cl in seq_len(n_clusters)) {
    members <- which(km$cluster == cl)
    if (!length(members)) next
    d <- rowSums((Z[members, , drop = FALSE] - matrix(km$centers[cl, ], length(members), ncol(Z), byrow = TRUE))^2)
    take <- members[order(d)][seq_len(min(k_cells, length(members)))]
    assign[take] <- next_id
    next_id <- next_id + 1L
  }
  rest <- which(assign == 0L)
  if (length(rest)) {
    # 余数细胞并入最近的已有簇（保持每簇 ≥k）
    for (r in rest) {
      d <- rowSums((matrix(Z[r, ], next_id - 1L, ncol(Z), byrow = TRUE) - km$centers[seq_len(next_id - 1L), , drop = FALSE])^2)
      assign[r] <- which.min(d)
    }
  }
  for (grp in unique(assign)) {
    sel <- which(assign == grp)
    cc <- cols[sel]
    mat_list[[length(mat_list) + 1L]] <- Matrix::rowSums(X[, sel, drop = FALSE])
    meta_rows[[length(meta_rows) + 1L]] <- data.frame(
      pb_id = paste0(key, "@", grp), key = key,
      P_ID = md$P_ID[cc[1]], Group = md$Group[cc[1]],
      celltype = md[[ct_col]][cc[1]], n_cells = length(cc),
      stringsAsFactors = FALSE)
  }
  done <- done + 1L
  if (done %% 10 == 0) logmsg("进度 %d/%d，已产出 %d 条 micro-pb，跳过 %d",
                              done, length(idx_by_key), length(mat_list), skipped)
}

if (!length(mat_list)) stop("没有产出任何 micro-pseudobulk")
M <- do.call(cbind, mat_list)
rownames(M) <- rownames(counts)
meta <- do.call(rbind, meta_rows)
logmsg("合计 %d 条 micro-pseudobulk，%d 个基因，用时 %.1f 分钟",
       ncol(M), nrow(M), as.numeric(difftime(Sys.time(), t0, units = "mins")))

# 定深归一化 + log1p（论文 M.2.2）
lib <- Matrix::colSums(M)
scale_f <- ifelse(lib > 0, target_depth / lib, 0)
Mn <- M %*% Diagonal(x = scale_f)
Mn@x <- log1p(Mn@x)

saveRDS(list(counts = M, norm = Mn, meta = meta, target_depth = target_depth, k = k_cells),
        file = file.path(out_dir, "micro_pb.rds"))
write.csv(meta, file.path(out_dir, "micro_pb_meta.csv"), row.names = FALSE)
writeLines(rownames(M), file.path(out_dir, "genes.txt"))
logmsg("写出 %s", file.path(out_dir, "micro_pb.rds"))

# ---- 配对（同一病人 + 同一细胞类型，post 与 pre 的 micro-pb 按 PCA 空间最近邻配对）----
# 论文 M.2.2 用 optimal transport 配对 perturbed 与 baseline；这里用「最近邻贪心」逼近，
# 差异记在 docs/63。配对后 δ = post - pre（都已在 log1p 空间）。
pair_pre <- list(); pair_delta <- list(); pair_meta <- list()
ct_levels <- unique(meta$celltype)
for (pt in unique(meta$P_ID)) {
  for (ct in ct_levels) {
    ip <- which(meta$P_ID == pt & meta$celltype == ct & meta$Group == "Pre")
    iq <- which(meta$P_ID == pt & meta$celltype == ct & meta$Group == "Post")
    if (length(ip) < 2 || length(iq) < 2) next
    sub <- Mn[, c(ip, iq), drop = FALSE]
    pcs2 <- min(20L, ncol(sub) - 2L)
    sv <- tryCatch(irlba::irlba(sub, nv = pcs2, nu = pcs2), error = function(e) NULL)
    if (is.null(sv)) next
    V <- sv$v                                   # pb x pc
    Zp <- V[seq_along(ip), , drop = FALSE]
    Zq <- V[length(ip) + seq_along(iq), , drop = FALSE]
    n_take <- min(40L, nrow(Zp), nrow(Zq))
    used <- rep(FALSE, nrow(Zp))
    for (r in seq_len(n_take)) {
      d <- rowSums((Zp - matrix(Zq[r, ], nrow(Zp), ncol(Zp), byrow = TRUE))^2)
      d[used] <- Inf
      j <- which.min(d); used[j] <- TRUE
      pre_row <- as.numeric(Mn[, ip[j]])
      post_row <- as.numeric(Mn[, iq[r]])
      pair_pre[[length(pair_pre) + 1L]] <- pre_row
      pair_delta[[length(pair_delta) + 1L]] <- post_row - pre_row
      pair_meta[[length(pair_meta) + 1L]] <- data.frame(
        pair_id = sprintf("%s__%s__%03d", pt, ct, r), P_ID = pt, celltype = ct,
        pre_pb = meta$pb_id[ip[j]], post_pb = meta$pb_id[iq[r]], stringsAsFactors = FALSE)
    }
  }
}
if (length(pair_pre)) {
  P <- do.call(rbind, pair_pre); D <- do.call(rbind, pair_delta); PM <- do.call(rbind, pair_meta)
  writeBin(as.vector(t(P)), file.path(out_dir, "pairs_pre.bin"), size = 4)
  writeBin(as.vector(t(D)), file.path(out_dir, "pairs_delta.bin"), size = 4)
  write.csv(PM, file.path(out_dir, "pairs_meta.csv"), row.names = FALSE)
  writeLines(c(sprintf("n_pairs=%d", nrow(P)), sprintf("n_genes=%d", ncol(P))),
             file.path(out_dir, "pairs_shape.txt"))
  logmsg("配对完成：%d 对（每 病人x细胞类型 最多 40 对）", nrow(P))
} else {
  logmsg("没有可配对的条件")
}

