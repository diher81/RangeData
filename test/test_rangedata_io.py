from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from rangedata.rangedata import RangeData
from rangedata.io import read_h5ad


def test_read_h5ad_from_small_file(tmp_path: Path) -> None:
    """Read a temporary H5AD file and verify its data and .var coordinates."""
    source = ad.AnnData(
        X=np.array([[1, 0], [0, 2]], dtype=np.int32),
        obs=pd.DataFrame(
            {"cell_type": ["A", "B"]},
            index=["cell_a", "cell_b"],
        ),
        var=pd.DataFrame(
            {
                "Chromosome": ["chr1", "chr1"],
                "Start": [0, 10],
                "End": [5, 15],
                "name": ["gene_a", "gene_b"],
            },
            index=["gene_a", "gene_b"],
        ),
    )

    filename = tmp_path / "small.h5ad"
    source.write_h5ad(filename)

    loaded = read_h5ad(filename)

    assert isinstance(loaded, RangeData)
    assert loaded.shape == (2, 2)
    np.testing.assert_array_equal(loaded.X, source.X)
    assert loaded.obs["cell_type"].tolist() == ["A", "B"]
    assert loaded.var.index.tolist() == ["gene_a", "gene_b"]
    assert loaded.var["Chromosome"].tolist() == ["chr1", "chr1"]
    assert loaded.var["Start"].tolist() == [0, 10]
    assert loaded.var["End"].tolist() == [5, 15]