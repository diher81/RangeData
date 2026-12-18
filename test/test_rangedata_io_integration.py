
import pytest
import pandas as pd

from rangedata.rangedata import RangeData


DATA_FILE_ENV = "RANGEDATA_TEST_H5AD"
EXPECTED_N_OBS = 18_279
EXPECTED_N_VARS = 1_364_141


"""Load the large H5AD file used by integration tests.

Run with
    RANGEDATA_TEST_H5AD="$HOME/path/to/file/gast_H3K4me3_2000_bins_ctype.h5ad" \
    uv run python -m pytest -m integration

The integration tests are skipped if the dataset path is not configured.
If a path is configured but the file is missing, fail to catch a bad path.
"""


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