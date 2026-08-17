#!/usr/bin/env python3
"""Run duddrop on the xBO350 inputs it was developed against.

Reproduces the aBO195 benchmark ranking exactly: the same 191 cells, the same
scores to floating-point precision.
"""

from pathlib import Path

import pandas as pd

import duddrop


PREPARED = Path("/n/data1/hms/scrb/chen/lab/bco/analyses/aBO195/ints/adaptive_qc_min10p")
CELLBENDER = Path(
    "/n/data1/hms/scrb/chen/lab/bco/experiments/xBO350/cellranger"
    "/xBO350_T1-260127-260131-260527/cellbender"
)


def main() -> None:
    metadata = pd.read_csv(PREPARED / "raw_metadata_mtdna.csv.gz").set_index("barcode")
    rna_pcs = pd.read_csv(PREPARED / "raw_rna_pcs.csv.gz").set_index("barcode")
    mcg_pcs = pd.read_csv(PREPARED / "raw_mcg_pcs.csv.gz").set_index("barcode")
    weights = pd.read_csv(PREPARED / "raw_modality_weights.csv.gz").set_index("barcode")

    result = duddrop.run(
        metadata=metadata,
        rna_pcs=rna_pcs,
        mcg_pcs=mcg_pcs,
        cellbender_dir=CELLBENDER,
        modality_weights=weights,
        fraction=0.05,
    )

    print(result)
    print(f"kept    {len(result.keep)}")
    print(f"dropped {len(result.dropped)}")
    print("\ndistribution check against the training sample:")
    print(result.shift[["feature", "median_shift_in_training_mads", "flagged"]].to_string(index=False))

    result.decisions.to_csv("duddrop_decisions.csv")
    print("\nwrote duddrop_decisions.csv")


if __name__ == "__main__":
    main()
