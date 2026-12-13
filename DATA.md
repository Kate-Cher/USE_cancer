# Data directory

```text
data/
├── catalogs/                             # Event, gene, RBP and cancer-gene annotations
│   ├── united.tsv                        # GENCODE and StringTie event catalog
│   ├── chess_catalog.tsv                 # CHESS event catalog
│   ├── united_chess_cds.tsv              # Event definitions used for counts
│   ├── gencode_protein_coding_sorted_ids.tsv
│   ├── cancerGeneList.tsv
│   ├── rbps.txt
│   └── RBP_functional_annotation_pmid32728246.csv
├── tcga/
│   ├── expression/
│   │   ├── TCGA-*_paired.txt             # Paired differential expression by cohort
│   │   └── TCGA_TPM_paired_1.csv         # Sample-level expression
│   ├── splicing/
│   │   ├── tcga_cohort_data.tsv.gz       # Cohort counts and annotated reference results
│   │   ├── tcga_dpsi_two_pass.tsv.gz     # Cohort-level splicing results
│   │   ├── tcga_article_two_pass_padj.tsv.gz
│   │   └── per_sample_tcga_dpsi.tsv      # Patient-level splicing data
│   ├── samples/
│   │   ├── paired_logFC_long_filt_100.tsv
│   │   └── per_sample_tcga_filt_100.tsv
│   └── survival/
│       ├── cBioportal_data.tsv            # Clinical data
│       ├── km_stat_up_expr_filt_100.tsv  # Survival results: up
│       └── km_stat_down_expr_filt_100.tsv # Survival results: down
├── network/                              # RBP perturbation datasets and paralog annotations
│   ├── Valcarcel_salmon_lfc_pc.csv
│   ├── RBPshRNAKD_salmon_lfc_pc_likeValcarcel.csv
│   ├── Valcarcel_salmon_dpsi.tsv
│   ├── Enc_salmon_dpsi.tsv
│   ├── paralogs_identity.tsv
│   └── rbp_paralogs_fams.tsv
├── figure4/
│   ├── input/rsf_dpsi.tsv                # Pooled RBP knockdown counts
│   └── kd_expression/
│       ├── CHX/*_KD.tsv                  # Differential expression with CHX
│       └── No_CHX/*_KD.tsv               # Differential expression without CHX
├── figure5/
│   └── qpcr_kd_fkbp14_sat1.tsv           # qPCR measurements
└── ruvg_replicates/
    ├── counts.txt                        # FeatureCounts matrix
    ├── RSF_RBP_pert_meta.csv             # Sample metadata
    ├── ctrl_genes.tsv                    # RUVg control genes
    └── normcorrected.csv                 # RUVg-corrected counts for clustering
```
