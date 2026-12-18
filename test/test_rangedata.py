from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyranges1 as pr
import pytest
from scipy import sparse
from typing import Any, cast

from rangedata import RangeData

def make_adata(var: pd.DataFrame) -> ad.AnnData:
    n_obs = 3
    n_vars = len(var)

    obs = pd.DataFrame(
        {"cell_type": ["A", "B", "A"]},
        index=["cell_1", "cell_2", "cell_3"],
    )

    # X =
    # cell 1: [0,  1,  2,  3]
    # cell 2: [4,  5,  6,  7]
    # cell 3: [8,  9, 10, 11]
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


def to_dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(cast(Any, matrix).toarray())
    return np.asarray(matrix)


def intervals(frame: pd.DataFrame) -> set[tuple[str, int, int]]:
    """Return the genomic intervals in a DataFrame as coordinate tuples.

    Reads the standardized ``Chromosome``, ``Start``, and ``End`` columns and
    returns each interval as ``(chromosome, start, end)``. Coordinates are
    converted to Python integers. Because the result is a set, duplicate
    intervals are represented only once; other columns and the index are ignored.
    """
    return {
        (chrom, int(start), int(end))
        for chrom, start, end in frame[["Chromosome", "Start", "End"]].itertuples(
            index=False, name=None
        )
    }


def tile_columns(rangedata: RangeData) -> dict[tuple[str, int, int], int]:
    """Map each tile's genomic coordinates to its column position in ``X``.

    Reads tile coordinates from ``rangedata.var`` in row order. The returned
    position is the corresponding matrix-column position, not the DataFrame
    index label. Assumes tile coordinates are unique and chromosome labels are
    strings.
    """
    columns: dict[tuple[str, int, int], int] = {}
    rows = rangedata.var[["Chromosome", "Start", "End"]].itertuples(index=False)

    for i, row in enumerate(rows):
        chromosome = row.Chromosome
        if not isinstance(chromosome, str):
            raise TypeError(f"Expected chromosome label to be a string; got {type(chromosome).__name__}.")

        columns[(chromosome, int(cast(Any, row.Start)), int(cast(Any, row.End)))] = i

    return columns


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
        "    ranges: ['Chromosome', 'Start', 'End']\n"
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


def test_tile_genome_sums_X_and_layer_and_updates_var_and_ranges(range_data):
    """Check tile coordinates, matrix aggregation, layers, and source immutability."""
    original_X = to_dense(range_data.X).copy()
    original_var = cast(pd.DataFrame, range_data.var).copy()

    # Reverse chromosome order to test that matrix columns follow target .var rows.
    tiled = range_data.tile_genome(
        chrom_sizes={"chr2": 40, "chr1": 20},
        tile_size=20,
    )

    expected_intervals = {
        ("chr1", 0, 20),
        ("chr2", 0, 20),
        ("chr2", 20, 40),
    }
    assert intervals(cast(pd.DataFrame, tiled.var)) == expected_intervals
    assert intervals(pd.DataFrame(tiled._ranges)) == expected_intervals
    assert tiled.shape == (3, 3)

    expected = {
        ("chr1", 0, 20): np.array([1, 9, 17]),
        ("chr2", 0, 20): np.array([0, 0, 0]),
        ("chr2", 20, 40): np.array([5, 13, 21]),
    }

    columns = tile_columns(tiled)                       # columns = {('chr1', 0, 20): 0, ('chr2', 0, 20): 1, ('chr2', 20, 40): 2}
    X_tiled = to_dense(tiled.X)                         # X_tiled = [[1, 0, 5], [9, 0, 13], [17, 0, 21]]
    counts_tiled = to_dense(tiled.layers["counts"])     # counts_tiled = [[1, 0, 5], [9, 0, 13], [17, 0, 21]]

    for interval, values in expected.items():           # first:     interval: ('chr1', 0, 20)   values: [ 1 9 17]
        np.testing.assert_array_equal(X_tiled[:, columns[interval]], values)
        np.testing.assert_array_equal(counts_tiled[:, columns[interval]], values)

    # The method returns a new object and leaves the input unchanged.
    np.testing.assert_array_equal(to_dense(range_data.X), original_X)
    pd.testing.assert_frame_equal(
        cast(pd.DataFrame, range_data.var),
        original_var,
    )
    assert "name" not in tiled.var.columns


def test_tile_genome_preserves_original_matrix_and_obs(range_data, source_adata):
    """Verify observation metadata and the stored original matrix survive tiling."""
    tiled = range_data.tile_genome(
        chrom_sizes={"chr1": 20, "chr2": 40},
        tile_size=20,
    )
    pd.testing.assert_frame_equal(
        cast(pd.DataFrame, tiled.obs),
        cast(pd.DataFrame, source_adata.obs),
    )
    np.testing.assert_array_equal(
        to_dense(tiled.obsm["X_original"]), source_adata.X
    )
    assert tiled.uns["rangedata_tiling"]["tile_size"] == 20
    assert tiled.uns["rangedata_tiling"]["n_source_bins"] == 4
    assert tiled.uns["rangedata_tiling"]["n_target_bins"] == 3


def test_tile_genome_supports_sparse_X_and_layers(source_adata):
    """Check that sparse X and layer matrices remain sparse after aggregation."""
    source_adata.X = sparse.csr_matrix(source_adata.X)
    source_adata.layers["counts"] = sparse.csr_matrix(
        source_adata.layers["counts"]
    )
    rangedata = RangeData(source_adata)
    tiled = rangedata.tile_genome(
        chrom_sizes={"chr1": 20, "chr2": 40},
        tile_size=20,
    )
    assert sparse.issparse(tiled.X)
    assert sparse.issparse(tiled.layers["counts"])
    np.testing.assert_array_equal(to_dense(tiled.X), to_dense(tiled.layers["counts"]))


def test_tile_genome_rejects_invalid_tile_sizes(range_data):
    """Reject zero-width tiles and non-integer widths with the documented errors."""
    with pytest.raises(ValueError, match="greater than zero"):
        range_data.tile_genome({"chr1": 20, "chr2": 40}, tile_size=0)
    with pytest.raises(TypeError, match="must be an integer"):
        range_data.tile_genome(
            {"chr1": 20, "chr2": 40},
            tile_size=cast(Any, 20.0),
        )


def test_tile_genome_rejects_tiles_smaller_than_source_bins(range_data):
    """Reject a tiling where a source interval crosses target-tile boundaries."""
    with pytest.raises(ValueError, match="not wholly contained"):
        range_data.tile_genome({"chr1": 20, "chr2": 40}, tile_size=3)


def test_tile_genome_rejects_missing_source_chromosome(range_data):
    """Reject chromosome-size input that omits a chromosome present in the source."""
    with pytest.raises(ValueError, match="No target tiles found"):
        range_data.tile_genome({"chr1": 20}, tile_size=20)


def test_tile_genome_rejects_overlapping_source_bins():
    """Reject overlapping source intervals because the aggregation assumes bins."""
    var = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [0, 5],
            "end": [6, 10],
            "name": ["overlap_a", "overlap_b"],
        },
        index=["overlap_a", "overlap_b"],
    )
    rangedata = RangeData(make_adata(var))
    with pytest.raises(ValueError, match="Source intervals overlap"):
        rangedata.tile_genome({"chr1": 10}, tile_size=10)


def test_slicing_and_copy_rebuild_ranges(range_data):
    """Ensure slicing and copying preserve RangeData and keep .var aligned with ranges."""
    subset = range_data[:, [0, 1]]
    copied = range_data.copy()
    assert isinstance(subset, RangeData)
    assert isinstance(copied, RangeData)
    assert len(subset._ranges) == subset.n_vars == 2
    assert intervals(pd.DataFrame(subset._ranges)) == intervals(
        cast(pd.DataFrame, subset.var)
    )
    assert intervals(pd.DataFrame(copied._ranges)) == intervals(
        cast(pd.DataFrame, copied.var)
    )