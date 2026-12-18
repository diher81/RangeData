import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from rangedata.rangedata import RangeData
from rangedata.io import read_h5ad

DATA_FILE_ENV = "RANGEDATA_TEST_H5AD"


@pytest.fixture
def small_range_data() -> RangeData:
    """Create a small in-memory RangeData object for unit tests."""
    obs = pd.DataFrame(index=["cell_a"])
    var = pd.DataFrame(
        {
            "Chromosome": ["chr1", "chr1"],
            "Start": [0, 10],
            "End": [5, 15],
            "name": ["gene_a", "gene_b"],
        },
        index=["gene_a", "gene_b"],
    )
    adata = ad.AnnData(
        X=np.array([[1, 2]]),
        obs=obs,
        var=var,
    )
    return RangeData(adata)


@pytest.fixture(scope="module")
def large_range_data() -> RangeData:
    """Load the large H5AD file used by integration tests.

    Run with
        RANGEDATA_TEST_H5AD="$HOME/path/to/file/gast_H3K4me3_2000_bins_ctype.h5ad" \
        uv run python -m pytest -m integration

    The integration tests are skipped if the dataset path is not configured.
    If a path is configured but the file is missing, fail to catch a bad path.
    """
    filename = os.environ.get(DATA_FILE_ENV)
    if not filename:
        pytest.skip(f"Set {DATA_FILE_ENV} to run this integration test.")

    data_file = Path(filename).expanduser()
    if not data_file.is_file():
        pytest.fail(f"{DATA_FILE_ENV} does not point to a file: {data_file}")

    return read_h5ad(data_file)
