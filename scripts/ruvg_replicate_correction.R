#!/usr/bin/env Rscript
# Reproduce the RUVg k=1 correction from catalogs/replicates_clustering/.Rhistory.
# Usage: Rscript ruvg_replicate_correction.R INPUT_DIR OUTPUT_DIR
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript ruvg_replicate_correction.R INPUT_DIR OUTPUT_DIR")
if (!requireNamespace("RUVSeq", quietly = TRUE)) stop("Install the Bioconductor package RUVSeq.")
suppressPackageStartupMessages(library(RUVSeq))
input <- args[[1]]
out <- args[[2]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
counts <- as.matrix(read.delim(file.path(input, "counts_kd.tsv"), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(input, "meta_kd.tsv"), row.names = 1, check.names = FALSE)
ctrl <- read.delim(file.path(input, "ctrl_genes.tsv"), header = FALSE)$V1
if (anyDuplicated(rownames(counts)) || anyDuplicated(rownames(meta))) stop("Duplicate genes or samples.")
if (!all(rownames(meta) %in% colnames(counts))) stop("Some metadata samples are missing from the count matrix.")
if (!all(ctrl %in% rownames(counts))) stop("Some control genes are missing from the count matrix.")
counts <- counts[, rownames(meta), drop = FALSE]
x <- betweenLaneNormalization(newSeqExpressionSet(counts), which = "upper")
set.seed(1)
y <- RUVg(x, ctrl, k = 1)
normalized <- as.matrix(assayData(y)$normalizedCounts)
write.csv(normalized, file.path(out, "normcorrected.csv"))
write.csv(log2(normalized + 1), file.path(out, "corrected_ruvg.csv"))
write.csv(data.frame(sample = rownames(meta), W_1 = pData(y)$W_1, row.names = NULL),
          file.path(out, "W1_with_samples.csv"), row.names = FALSE)
cat("RUVg done: controls =", length(ctrl), "samples =", ncol(counts),
    "| W1 vs replicate r =", round(cor(pData(y)$W_1, meta$replicate), 3), "\n")
