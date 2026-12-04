from pathlib import Path

import anndata as ad
import pyranges1 as pr

from .rangedata import RangeData

def read_h5ad(filename: str | Path) -> RangeData:
    """Read an H5AD file and return its contents as a RangeData object."""
    adata = ad.read_h5ad(filename)
    return RangeData(adata)


def read_bed(filename: str | Path) -> pr.PyRanges:
    """Read a BED file and return its intervals as PyRanges."""
    return pr.read_bed(Path(filename))

