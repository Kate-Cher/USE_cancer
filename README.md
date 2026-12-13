# Deep Connectivity of Unproductive Splicing Networks Shapes Gene Expression in Cancer

**Ekaterina Chernyavskaya\***, **Antonina Kuznetsova\***, **Lev Zavileyskiy\***, Dmitry Skvortsov, Olga A. Dontsova, Dmitri D. Pervouchine

Unproductive splicing produces transcripts that are degraded by nonsense-mediated mRNA decay and can regulate gene expression. This study combines TCGA data with RBP perturbation experiments to investigate how changes in unproductive splicing and RBP expression are connected in cancer. Expression-network analysis and knockdown experiments under NMD-active and NMD-inhibited conditions reveal a densely connected RBP network and shared responses to perturbations of different regulators, consistent with the propagation of regulatory effects across the network.

## Repository contents

- [`analysis.ipynb`](analysis.ipynb) contains the analyses and figure code.
- [`scripts/`](scripts/) and [`dependencies/`](dependencies/) contain supporting code.
- [`metadata/`](metadata/) contains sample metadata.
- [`outputs/`](outputs/) contains supplementary tables of recurrent and survival-associated events.
- [`DATA.md`](DATA.md) describes the expected layout of the analysis data.

## Data availability

Most analysis inputs are included in `data/`. The five files too large for the repository are available from the authors upon request. Place them in `data/` using the layout in [`DATA.md`](DATA.md). Alternatively, set `USE_CANCER_DATA_DIR` to a complete data directory before launching Jupyter.

## Running the analysis

The notebook uses Python 3.10 and the packages listed in [`requirements.txt`](requirements.txt). From the repository directory:

```bash
python -m pip install -r requirements.txt
jupyter notebook analysis.ipynb
```

The GO enrichment section requires an internet connection to Enrichr. Recomputing the RUVg correction requires R and the Bioconductor package RUVSeq; the notebook also supports plotting from the supplied corrected counts.
