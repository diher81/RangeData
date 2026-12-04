import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyranges1 as pr
import pytest

from rangedata.rangedata import RangeData
from rangedata.io import read_h5ad, read_bed


DATA_FILE_ENV = "RANGEDATA_TEST_H5AD"
EXPECTED_N_OBS = 18_279
EXPECTED_N_VARS = 1_364_141


@pytest.fixture(scope="module")
def large_range_data() -> RangeData:
    """Load the optional large H5AD file used by integration tests.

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


def test_read_bed_from_small_file(tmp_path: Path) -> None:
    """Read a BED3 file and check the returned PyRanges intervals."""
    filename = tmp_path / "small.bed"
    filename.write_text(
        "chr1\t0\t5\nchr2\t10\t15\n",
        encoding="utf-8",
    )

    ranges = read_bed(filename)

    assert isinstance(ranges, pr.PyRanges)
    assert ranges["Chromosome"].tolist() == ["chr1", "chr2"]
    assert ranges["Start"].tolist() == [0, 10]
    assert ranges["End"].tolist() == [5, 15]



@pytest.mark.integration
def test_dimensions(large_range_data: RangeData) -> None:
    """Check the expected dimensions of the optional large test dataset."""
    assert large_range_data.n_obs == EXPECTED_N_OBS
    assert large_range_data.n_vars == EXPECTED_N_VARS
    assert large_range_data.X.shape == (EXPECTED_N_OBS, EXPECTED_N_VARS)


@pytest.mark.integration
def test_var_is_dataframe_with_range_columns(
    large_range_data: RangeData,
) -> None:
    """Check that loading preserves .var as a DataFrame with range columns."""
    var = large_range_data.var

    assert isinstance(var, pd.DataFrame)
    assert {"Chromosome", "Start", "End"}.issubset(var.columns)


