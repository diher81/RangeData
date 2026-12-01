import anndata as ad
import numpy as np
import pandas as pd
import pyranges1 as pr
import pytest

from rangedata import RangeData


def make_adata(var: pd.DataFrame) -> ad.AnnData:
    n_obs = 3
    n_vars = len(var)

    obs = pd.DataFrame(
        {"cell_type": ["A", "B", "A"]},
        index=["cell_1", "cell_2", "cell_3"],
    )
    X = np.arange(n_obs * n_vars).reshape(n_obs, n_vars)

    result = ad.AnnData(X=X, obs=obs, var=var)
    result.layers["counts"] = X.copy()
    return result


@pytest.fixture
def source_adata() -> ad.AnnData:
    var = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr2", "chr2"],
            "start": [0, 10, 20, 30],
            "end": [5, 15, 25, 35],
            "name": ["gene_a", "gene_b", "gene_c", "gene_d"],
        },
        index=["id_a", "id_b", "id_c", "id_d"],
    )
    return make_adata(var)


@pytest.fixture
def range_data(source_adata: ad.AnnData) -> RangeData:
    return RangeData(source_adata)


def test_initializes_from_anndata(
    source_adata: ad.AnnData,
    range_data: RangeData,
) -> None:
    assert isinstance(range_data, RangeData)
    assert isinstance(range_data, ad.AnnData)

    assert range_data.shape == source_adata.shape
    np.testing.assert_array_equal(range_data.X, source_adata.X)
    assert range_data.obs.equals(source_adata.obs)
    assert range_data.layers["counts"].shape == source_adata.layers["counts"].shape


def test_renames_anndata_range_columns(range_data: RangeData) -> None:
    assert {"Chromosome", "Start", "End"}.issubset(range_data.var.columns)
    assert "chrom" not in range_data.var.columns
    assert "start" not in range_data.var.columns
    assert "end" not in range_data.var.columns

    assert range_data.var.index.tolist() == ["id_a", "id_b", "id_c", "id_d"]


def test_accepts_var_with_pyranges_column_names() -> None:
    var = pd.DataFrame(
        {
            "Chromosome": ["chr1", "chr2"],
            "Start": [0, 10],
            "End": [5, 15],
        },
        index=["id_a", "id_b"],
    )
    source = make_adata(var)

    result = RangeData(source)

    assert {"Chromosome", "Start", "End"}.issubset(result.var.columns)
    assert result.var.index.tolist() == ["id_a", "id_b"]


def test_rejects_var_without_required_range_columns() -> None:
    var = pd.DataFrame(
        {
            "chromo": ["chr1", "chr1", "chr2", "chr2"],
            "start": [0, 10, 20, 30],
            "end": [5, 15, 25, 35],
            "gene_name": ["gene_a", "gene_b", "gene_c", "gene_d"]},
        index=["id_a", "id_b", "id_c", "id_d"],
    )
    source = make_adata(var)

    with pytest.raises(ValueError, match="Input must contain either"):
        RangeData(source)


def test_var_ranges_is_stored_and_aligned(range_data: RangeData) -> None:
    ranges = range_data.var_ranges

    assert isinstance(ranges, pr.PyRanges)
    assert {"Chromosome", "Start", "End"}.issubset(ranges.columns)
    assert len(ranges) == range_data.n_vars

    assert "_range_position" in ranges.columns
    assert ranges["_range_position"].is_unique
    assert sorted(ranges["_range_position"].tolist()) == list(
        range(range_data.n_vars)
    )


def test_build_var_ranges(range_data: RangeData) -> None:
    ranges = range_data._build_var_ranges(range_data.var)
    position_column = range_data._range_position_column

    assert isinstance(ranges, pr.PyRanges)
    assert position_column in ranges.columns
    assert len(ranges) == range_data.n_vars


def test_sync_var_from_var_ranges_subsets_variables_and_x(
    range_data: RangeData,
) -> None:
    transformed = range_data.var_ranges
    position_column = range_data._range_position_column

    # Omit the range corresponding to id_b.
    transformed = transformed.loc[transformed[position_column] != 1]

    updated = range_data._sync_var_from_var_ranges(transformed)

    assert updated.var.index.tolist() == ["id_a", "id_c", "id_d"]
    np.testing.assert_array_equal(
        updated.X,
        range_data.X[:, [0, 2, 3]],
    )
    np.testing.assert_array_equal(
        updated.layers["counts"],
        range_data.layers["counts"][:, [0, 2, 3]],
    )
    assert range_data.n_vars == 4  # The source object is unchanged.


def test_var_ranges_returns_a_defensive_copy(
        range_data: RangeData,
) -> None:
    original_starts = range_data.var_ranges["Start"].tolist()

    exposed_ranges = range_data.var_ranges
    exposed_ranges["Start"] = [-1] * len(exposed_ranges)

    # Editing the returned copy must not change the stored ranges.
    assert range_data.var_ranges["Start"].tolist() == original_starts


def test_string_and_repr(range_data: RangeData) -> None:
    expected = (
        "rangedata object with n_obs × n_vars = 3 × 4\n"
        "    obs: ['cell_type']\n"
        "    var: ['Chromosome', 'Start', 'End', 'name']\n"
    )

    assert str(range_data) == expected
    assert repr(range_data) == expected


def test_sync_raises_if_position_column_is_missing(
    range_data: RangeData,
) -> None:
    position_column = range_data._range_position_column
    ranges = range_data.var_ranges.drop(columns=[position_column])
    ranges = pr.PyRanges(ranges)

    with pytest.raises(ValueError, match="must retain"):
        range_data._sync_var_from_var_ranges(ranges)


def test_sync_raises_if_position_cannot_be_converted_to_integer(
    range_data: RangeData,
) -> None:
    position_column = range_data._range_position_column
    ranges = range_data.var_ranges
    positions = list(range(len(ranges)))
    positions[1] = "not-an-integer"
    ranges[position_column] = positions

    with pytest.raises(ValueError, match="Range positions must be integers"):
        range_data._sync_var_from_var_ranges(ranges)


def test_sync_raises_if_position_is_fractional(
    range_data: RangeData,
) -> None:
    position_column = range_data._range_position_column
    ranges = range_data.var_ranges
    positions = [0.0, 1.5, 2.0, 3.0]
    ranges[position_column] = positions

    with pytest.raises(ValueError, match="Range positions must be integers"):
        range_data._sync_var_from_var_ranges(ranges)


def test_sync_raises_if_positions_are_not_unique(
    range_data: RangeData,
) -> None:
    position_column = range_data._range_position_column
    ranges = range_data.var_ranges
    ranges[position_column] = [0, 0, 2, 3]

    with pytest.raises(ValueError, match="unique variable position"):
        range_data._sync_var_from_var_ranges(ranges)


def test_sync_raises_if_position_is_out_of_bounds(
    range_data: RangeData,
) -> None:
    position_column = range_data._range_position_column
    ranges = range_data.var_ranges
    ranges[position_column] = [0, 1, 2, range_data.n_vars]

    with pytest.raises(ValueError, match="outside the current"):
        range_data._sync_var_from_var_ranges(ranges)


def test_constructor_raises_if_var_has_no_range_columns() -> None:
    var = pd.DataFrame(
        {"gene_name": ["gene_a", "gene_b", "gene_c", "gene_d"]},
        index=["id_a", "id_b", "id_c", "id_d"],
    )
    source = make_adata(var)

    with pytest.raises(ValueError, match="Input must contain either"):
        RangeData(source)