#!/usr/bin/env Rscript
# Cohort QC: patient x Group x effect, to decide the analysis subsets.
suppressPackageStartupMessages({ library(qs) })
qs_path <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(qs_path)) qs_path <- "data/raw/zuominglei/all_cluster.qs"
obj <- qs::qread(qs_path)
m <- obj@meta.data
cat("cells:", nrow(m), "\n\n")

cat("== P_num x Group\n"); print(table(m$P_num, m$Group, useNA = "ifany"))
cat("\n== patients with both Pre and Post (P_num == 3)\n")
m3 <- m[m$P_num == 3, ]
pairs <- tapply(as.character(m3$Group), as.character(m3$P_ID),
                function(g) all(c("Pre", "Post") %in% g))
cat("paired patients:", sum(pairs), "of", length(pairs), "\n")
print(names(pairs)[pairs])

cat("\n== effect label per patient (PEffect2 unique within patient?)\n")
eff <- tapply(as.character(m$PEffect2), as.character(m$P_ID),
              function(x) paste(sort(unique(na.omit(x))), collapse = "/"))
print(table(eff))
cat("\npatients with a single label:", sum(grepl("^[^/]+$", eff)), "\n")

cat("\n== P_num x PEffect2\n"); print(table(m$P_num, m$PEffect2, useNA = "ifany"))

cat("\n== celltype x Group\n"); print(table(m$celltype, m$Group))
cat("\n== Anno top 15 x Group\n")
top <- names(sort(table(m$Anno), decreasing = TRUE))[1:15]
print(table(m$Anno[m$Anno %in% top], m$Group[m$Anno %in% top]))

cat("\n== cells per patient x group (P_num==3, first 12 rows)\n")
tb <- table(m3$P_ID, m3$Group)
print(head(tb, 12))

cat("\n== layer classes\n")
for (l in SeuratObject::Layers(obj[["RNA"]])) {
  x <- SeuratObject::LayerData(obj, assay = "RNA", layer = l)
  cat(l, class(x)[1], paste(dim(x), collapse = "x"), "\n")
}
