"""Command-line access to the parts that must run in a clean interpreter.

R sessions frequently preload their own HDF5 library, which makes `import h5py`
fail inside the R process with an undefined-symbol error. The CellBender read is
therefore also exposed as a subprocess entry point, so the R wrapper can extract
the table in a clean interpreter and hand the result back as a plain data frame.

    python -m duddrop cellbender --cellbender-dir DIR --barcodes FILE --output OUT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _cellbender(args: argparse.Namespace) -> int:
    from .cellbender import read_cellbender

    barcodes = [
        line.strip() for line in Path(args.barcodes).read_text().splitlines() if line.strip()
    ]
    table = read_cellbender(args.cellbender_dir, barcodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output)
    print(f"wrote {args.output}: {len(table)} barcodes", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="duddrop", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cb = sub.add_parser("cellbender", help="extract CellBender outputs to a CSV")
    cb.add_argument("--cellbender-dir", type=Path, required=True)
    cb.add_argument("--barcodes", type=Path, required=True,
                    help="text file with one barcode per line, in the desired order")
    cb.add_argument("--output", type=Path, required=True)
    cb.set_defaults(func=_cellbender)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
