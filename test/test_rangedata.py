from pathlib import Path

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
    """Check that construction preserves the AnnData shape, observations, expression matrix, and layer."""
    assert isinstance(range_data, RangeData)

    assert range_data.shape == source_adata.shape
    np.testing.assert_array_equal(
        range_data.X,
        source_adata.X
    )
    np.testing.assert_array_equal(
        range_data.layers["counts"],
        source_adata.layers["counts"],
    )
    assert range_data.layers["counts"].shape == source_adata.layers["counts"].shape


def test_constructor_preserves_original_matrix(
        source_adata: ad.AnnData,
        range_data: RangeData,
) -> None:
    """Check that X_original retains the input matrix independently of X."""
    expected_x = source_adata.X.copy()

    np.testing.assert_array_equal(range_data.obsm["X_original"], expected_x)


def test_changing_working_matrix_does_not_alter_the_saved_original(
        source_adata: ad.AnnData,
        range_data: RangeData,
) -> None:
    """Changing the working matrix must not alter the saved original."""
    expected_x = source_adata.X.copy()

    range_data.X[0, 0] = -1
    np.testing.assert_array_equal(range_data.obsm["X_original"], expected_x)


def test_constructor_renames_anndata_range_columns(range_data: RangeData) -> None:
    """Check that standard AnnData range columns are renamed to PyRanges column names."""
    assert {"Chromosome", "Start", "End"}.issubset(range_data.var.columns)
    assert "chrom" not in range_data.var.columns
    assert "start" not in range_data.var.columns
    assert "end" not in range_data.var.columns

    assert range_data.var.index.tolist() == ["id_a", "id_b", "id_c", "id_d"]


def test_constructor_accepts_var_with_pyranges_column_names() -> None:
    """Check that construction accepts and preserves PyRanges-style .var columns."""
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

    assert list(result.var.columns) == ["Chromosome", "Start", "End"]
    assert result.var.index.tolist() == ["id_a", "id_b"]
    for column in ("Chromosome", "Start", "End"):
        assert result.var[column].tolist() == var[column].tolist()


def test_constructor_rejects_var_without_required_range_columns() -> None:
    """Check that construction rejects .var with an incomplete set of range columns."""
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


def test_string_and_repr(range_data: RangeData) -> None:
    """Check that str() and repr() return the expected summary."""
    expected = (
        "rangedata object with n_obs × n_vars = 3 × 4\n"
        "    obs: ['cell_type']\n"
        "    var: ['Chromosome', 'Start', 'End', 'name']\n"
        "    ranges: ['Chromosome', 'Start', 'End', 'name']\n"
        "    X_original: 3 × 4\n"
        "    BED tracks:\n"
        "        (none)"
    )

    assert str(range_data) == expected
    assert repr(range_data) == expected


def test_constructor_raises_if_var_has_no_range_columns() -> None:
    """Check that construction rejects .var with no recognized range columns."""
    var = pd.DataFrame(
        {"gene_name": ["gene_a", "gene_b", "gene_c", "gene_d"]},
        index=["id_a", "id_b", "id_c", "id_d"],
    )
    source = make_adata(var)

    with pytest.raises(ValueError, match="Input must contain either"):
        RangeData(source)


def test_read_bed_from_small_file(tmp_path: Path, range_data) -> None:
    """Read a BED3 file and check the returned PyRanges intervals."""
    key_added = "peaks"
    filename = tmp_path / "small.bed"
    filename.write_text(
        "chr1\t0\t5\nchr2\t10\t15\n",
        encoding="utf-8",
    )

    range_data.load_bed(filename, key_added)

    assert isinstance(range_data.features[key_added], pr.PyRanges)
    assert range_data.features[key_added]["Chromosome"].tolist() == ["chr1", "chr2"]
    assert range_data.features[key_added]["Start"].tolist() == [0, 10]
    assert range_data.features[key_added]["End"].tolist() == [5, 15]