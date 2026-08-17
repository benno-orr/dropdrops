# duddrop

Drop the low-quality cells that blur otherwise distinct cell types.

`duddrop` ranks every cell by how much it looks like a technical dud *relative to
its own neighbourhood*, then flags the worst few percent. It combines two kinds
of evidence:

- **Local QC deviations** — one-sided MAD-z of transcripts, nuclear fragments,
  mitochondrial RNA percentage and mitochondrial DNA-fragment percentage, each
  measured against a cell's nearest neighbours in RNA-PC, mCG-PC and a
  modality-weighted joint (WNN) PC space. Twelve predictors.
- **CellBender posterior outputs**, passed straight through: cell probability,
  background fraction, inferred cell size, droplet efficiency, corrected counts,
  and two ambient-profile similarity terms. Seven predictors.

Asking "is this cell worse than the cells it sits next to" rather than "is this
cell shallow" is what keeps the method from deleting genuinely low-depth cell
types. A global depth cutoff on the development sample retained 3% of predicted
microglia; duddrop's benchmark removes none of them.

## Install

```bash
pip install -e /n/data1/hms/scrb/chen/lab/bco/packages/duddrop
```

## Python

```python
import duddrop

result = duddrop.run(
    metadata=metadata,          # txs, txs_pct_mt, and either
                                # (nuclear_frags, frags_pct_mt) or (frags, frags_chrM)
    rna_pcs=rna_pcs,            # cells x PCs
    mcg_pcs=mcg_pcs,            # cells x PCs
    cellbender_dir="…/cellbender",
    modality_weights=weights,   # optional; equal weighting if omitted
    fraction=0.05,
)

result.summary["n_dropped"]
clean = adata[result.keep]
```

`result.decisions` carries `duddrop_score`, `duddrop_call`, `duddrop_keep` and
`duddrop_scorable`, one row per input cell in input order.

## R

The R layer extracts from a Seurat object, calls Python through `reticulate`,
and writes the results back into `meta.data`. All statistics live in Python so
there is one implementation to maintain.

```r
library(reticulate)
source("/n/data1/hms/scrb/chen/lab/bco/packages/duddrop/R/duddrop.R")

dd_use_python("~/.conda/envs/jupyter_env/bin/python")   # optional

seurat <- dd_score(seurat, cellbender_dir = "…/cellbender", fraction = 0.05)
table(seurat$duddrop_call)

clean <- dd_filter(seurat)
```

`dd_score()` expects `rna_pca` and `mcg_pca` reductions (it falls back to `pca`
for RNA) and the same metadata columns as the Python entry point. If WNN
modality weights are present in `meta.data` they are used; otherwise the two
modalities are weighted equally.

## Inputs

| Input | Requirement |
|---|---|
| `txs`, `txs_pct_mt` | required |
| `nuclear_frags`, `frags_pct_mt` | required, or derivable from `frags` and `frags_chrM` |
| RNA PCs, mCG PCs | both required; a cell missing either is scored `NaN`, never dropped |
| CellBender run directory | `cellbender_output.h5` required; the raw 10x matrix is discovered from the CellBender log or the sibling `outs/` for the two ambient terms, and those two columns are `NaN` if it cannot be found |

Cells that cannot be scored are never flagged. Absence of evidence is not
evidence of a dud.

## What the model is, and what it is not

The bundled random forest was trained on **xBO350** (adult mouse brain,
slide-tags RNA + mCG) under a weakly supervised scheme: high-quality anchors
were coherent biological-core cells, low-quality anchors were non-core cells in
the top 5% of a transparent technical-bridge harm target, and the ambiguous
middle was scored after fitting. `duddrop.TRAINING_PROVENANCE` records this.

On its development sample, culling the top 5% gave:

| Metric | Value |
|---|---|
| Parent-type separation gain after RNA-PCA/WNN refit | 8.94% |
| Fine cell-type separation gain | 1.54% |
| High-confidence core cells removed | **0** |
| Worst core-type retention | **100%** |

It beat a 12-feature QC-only model (5.14%, 2 core cells lost) and a variant
using CellBender as local deviations instead of directly (6.84%, 1 cell lost).

**It has not been validated on any other sample.** Two things follow:

1. The score is a **ranking statistic**, not a calibrated probability. Its
   absolute scale has no fixed meaning across samples, which is why `duddrop`
   culls a fraction of the ranking rather than thresholding the score. Do not
   compare raw scores between datasets.
2. Every run reports a **distribution check** (`result.shift`) comparing this
   sample's predictors against the training distribution, over the cells the
   model actually scores. A flagged feature means the model is extrapolating
   there and the ranking should be treated as provisional. The R wrapper raises
   this as a warning.

One predictor, CellBender cell probability, is saturated for retained barcodes —
it sits against 1.0 for the large majority — so its training scale is degenerate
and the shift check reports it as not assessable rather than pretending to
measure it. Read its `fraction_outside_training_iqr` instead.

Choosing 5% is a policy decision, not a distributional one: the score is
unimodal with a long right tail and has no natural valley to cut at. Larger
fractions buy more separation at real cost — on the development sample, going to
10% roughly doubles the gain but starts removing core cells and drops worst-case
core-type retention to 95.6%.

## Development

```bash
cd /n/data1/hms/scrb/chen/lab/bco/packages/duddrop
python -m pytest tests/ -q
python examples/run_python.py     # reproduces the aBO195 benchmark ranking
```

Method development, benchmarks and the alternatives that were rejected are in
`analyses/aBO195`, principally
`outs/reports/xBO350_cellbender_augmented_qc_models.md`.
