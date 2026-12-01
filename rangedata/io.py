from pathlib import Path

import anndata as ad

from rangedata import RangeData

def read_h5ad(filename: str | Path) -> RangeData:
    adata = ad.read_h5ad(filename)
    return RangeData(adata)

