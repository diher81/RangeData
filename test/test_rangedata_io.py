import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyranges1 as pr
import pytest
from pandas.testing import assert_frame_equal

from rangedata.rangedata import RangeData
from rangedata.io import read_h5ad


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


def test_var_ranges_returns_a_defensive_copy(
    small_range_data: RangeData,
) -> None:
    """Changing the returned ranges must not change RangeData's stored ranges."""
    original_start = small_range_data._var_ranges["Start"].iloc[0]

    exposed_ranges = small_range_data.var_ranges
    exposed_ranges["Start"] = exposed_ranges["Start"] + 1

    assert small_range_data._var_ranges["Start"].iloc[0] == original_start


def test_read_h5ad_from_small_file(tmp_path: Path) -> None:
    """Read a temporary H5AD file and verify ranges are reconstructed from .var."""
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
    # Use pytest's temporary directory so this test needs no external data file.
    filename = tmp_path / "small.h5ad"
    source.write_h5ad(filename)

    loaded = read_h5ad(filename)

    assert isinstance(loaded, RangeData)
    assert loaded.shape == (2, 2)
    np.testing.assert_array_equal(loaded.X, source.X)
    assert loaded.obs["cell_type"].tolist() == ["A", "B"]
    assert loaded.var["Start"].tolist() == [0, 10]

    ranges = loaded.var_ranges
    assert isinstance(ranges, pr.PyRanges)
    assert ranges["Start"].tolist() == [0, 10]


@pytest.mark.integration
def test_dimensions(large_range_data: RangeData) -> None:
    """Check the expected dimensions of the optional large test dataset."""
    assert large_range_data.n_obs == EXPECTED_N_OBS
    assert large_range_data.n_vars == EXPECTED_N_VARS
    assert large_range_data.X.shape == (EXPECTED_N_OBS, EXPECTED_N_VARS)


@pytest.mark.integration
def test_var_remains_a_dataframe(large_range_data: RangeData) -> None:
    """Check that loading the file preserves .var as a DataFrame with coordinates."""
    assert isinstance(large_range_data.var, pd.DataFrame)
    assert {"Chromosome", "Start", "End"}.issubset(large_range_data.var.columns)


@pytest.mark.integration
def test_var_ranges_has_expected_columns(large_range_data: RangeData) -> None:
    """Check the public ranges property type, required columns, and row count."""
    ranges = large_range_data.var_ranges

    assert isinstance(ranges, pr.PyRanges)
    assert {"Chromosome", "Start", "End"}.issubset(ranges.columns)
    assert len(ranges) == large_range_data.n_vars


@pytest.mark.integration
def test_var_ranges_matches_var_coordinates(
    large_range_data: RangeData,
) -> None:
    """Check that each stored range matches its corresponding .var coordinates."""
    position_column = large_range_data._range_position_column

    expected = (
        large_range_data.var[["Chromosome", "Start", "End"]]
        .reset_index(drop=True)
    )
    expected.insert(0, position_column, range(len(expected)))

    actual = pd.DataFrame(large_range_data.var_ranges)
    actual = (
        actual.sort_values(position_column)
        .reset_index(drop=True)
    )
    actual = actual[expected.columns]

    assert_frame_equal(actual, expected)