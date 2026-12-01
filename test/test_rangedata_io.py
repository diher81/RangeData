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
    filename = os.environ.get(DATA_FILE_ENV)
    if not filename:
        pytest.skip(f"Set {DATA_FILE_ENV} to run this integration test.")

    data_file = Path(filename).expanduser()
    if not data_file.is_file():
        pytest.fail(f"{DATA_FILE_ENV} does not point to a file: {data_file}")

    return read_h5ad(data_file)


@pytest.fixture
def small_range_data() -> RangeData:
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
    original_start = small_range_data._var_ranges["Start"].iloc[0]

    exposed_ranges = small_range_data.var_ranges
    exposed_ranges["Start"] = exposed_ranges["Start"] + 1

    assert small_range_data._var_ranges["Start"].iloc[0] == original_start


@pytest.mark.integration
def test_dimensions(large_range_data: RangeData) -> None:
    assert large_range_data.n_obs == EXPECTED_N_OBS
    assert large_range_data.n_vars == EXPECTED_N_VARS
    assert large_range_data.X.shape == (EXPECTED_N_OBS, EXPECTED_N_VARS)


@pytest.mark.integration
def test_var_remains_a_dataframe(large_range_data: RangeData) -> None:
    assert isinstance(large_range_data.var, pd.DataFrame)
    assert {"Chromosome", "Start", "End"}.issubset(large_range_data.var.columns)


@pytest.mark.integration
def test_var_ranges_has_expected_columns(large_range_data: RangeData) -> None:
    ranges = large_range_data.var_ranges

    assert isinstance(ranges, pr.PyRanges)
    assert {"Chromosome", "Start", "End"}.issubset(ranges.columns)
    assert len(ranges) == large_range_data.n_vars


@pytest.mark.integration
def test_var_ranges_matches_var_coordinates(
    large_range_data: RangeData,
) -> None:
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