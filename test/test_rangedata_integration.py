from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from rangedata.rangedata import RangeData


DATA_FILE_ENV = "RANGEDATA_TEST_H5AD"
EXPECTED_N_OBS = 18_279
EXPECTED_N_VARS = 1_364_141
TILE_SIZE = 10_000


"""Load the large H5AD file used by integration tests.

Run with
    RANGEDATA_TEST_H5AD="$HOME/path/to/file/gast_H3K4me3_2000_bins_ctype.h5ad" \
    uv run python -m pytest -m integration
Debug 1 test with
    RANGEDATA_TEST_H5AD="$HOME/path/to/file/gast_H3K4me3_2000_bins_ctype.h5ad" \
    uv run python -m pytest \
    test/test_rangedata_integration.py::test_tile_genome_large_dataset_assigns_source_columns_to_correct_tiles \
    -vv -s

The integration tests are skipped if the dataset path is not configured.
If a path is configured but the file is missing, fail to catch a bad path.
"""


def _as_dataframe(frame: Any) -> pd.DataFrame:
    """Return an in-memory DataFrame from AnnData's axis-table union type."""
    if isinstance(frame, pd.DataFrame):
        return frame
    return frame.to_memory()


def _to_dense(matrix: Any) -> np.ndarray:
    """Convert a dense or SciPy sparse matrix-like value to a NumPy array."""
    if sparse.issparse(matrix):
        return np.asarray(cast(Any, matrix).toarray())
    return np.asarray(matrix)


def _chrom_sizes_from_source(rangedata: RangeData) -> dict[str, int]:
    """Create valid test chromosome sizes from the source interval coordinates.

    This derives an upper bound from the largest source ``End`` on each
    chromosome. It is sufficient for testing tiling and does not claim to be an
    authoritative assembly chromosome-size table.
    """
    var = _as_dataframe(rangedata.var)
    grouped = var.groupby("Chromosome", sort=False)["End"].max()
    return {str(chromosome): int(end) for chromosome, end in grouped.items()}


@pytest.mark.integration
def test_large_dataset_has_expected_shape(large_range_data: RangeData) -> None:
    """Verify that the configured integration fixture is the expected dataset."""
    assert large_range_data.n_obs == EXPECTED_N_OBS
    assert large_range_data.n_vars == EXPECTED_N_VARS


@pytest.mark.integration
def test_tile_genome_large_dataset_preserves_dimensions_and_totals(
    large_range_data: RangeData,
) -> None:
    """Verify large-scale tiling preserves observations and per-row matrix totals.

    The source bins are expected to be wholly contained in 10,000-base-pair
    tiles. Since tiling only combines columns, every observation's total across
    all variables should remain unchanged.
    """
    chrom_sizes = _chrom_sizes_from_source(large_range_data)
    original_shape = large_range_data.shape
    original_var = _as_dataframe(large_range_data.var).copy()

    tiled = large_range_data.tile_genome(
        chrom_sizes=chrom_sizes,
        tile_size=TILE_SIZE,
    )

    assert tiled.n_obs == original_shape[0]
    assert tiled.n_vars > 0
    assert tiled.n_vars < original_shape[1]
    assert tiled.shape[0] == EXPECTED_N_OBS
    assert tiled.shape[1] < EXPECTED_N_VARS

    # Checking that tiling preserves each observation’s total
    np.testing.assert_allclose(
        _to_dense(large_range_data.X.sum(axis=1)).ravel(),
        _to_dense(tiled.X.sum(axis=1)).ravel(),
    )

    # tile_genome() must return a new object and leave the source metadata alone.
    pd.testing.assert_frame_equal(_as_dataframe(large_range_data.var), original_var)
    assert large_range_data.shape == original_shape


@pytest.mark.integration
def test_tile_genome_large_dataset_assigns_source_columns_to_correct_tiles(
    large_range_data: RangeData,
) -> None:
    """Check sampled tile values against independently computed source-column sums.

    The expected values are calculated directly from source ``.var`` coordinates,
    rather than using RangeData's internal mapping implementation. This provides
    a stronger correctness check than testing only the output shape.
    """
    chrom_sizes = _chrom_sizes_from_source(large_range_data)
    tiled = large_range_data.tile_genome(
        chrom_sizes=chrom_sizes,
        tile_size=TILE_SIZE,
    )

    source_var = _as_dataframe(large_range_data.var)
    tiled_var = _as_dataframe(tiled.var)

    source_coordinates = source_var[["Chromosome", "Start", "End"]]
    tiled_coordinates = tiled_var[["Chromosome", "Start", "End"]]

    # Select a bounded number of source bins so the test does not perform
    # redundant work across the full 1.36-million-column input matrix.
    # limits the test to at most 25 source intervals.
    sample_count = min(25, len(source_coordinates))
    # selects 25 intervals spread across the table rather than checking only the first 25.
    sample_indices = np.linspace(
        0,
        len(source_coordinates) - 1,
        num=sample_count,
        dtype=np.int64,
    )

    # The test then checks whether each selected interval was assigned to the correct tile.
    # It does not independently recompute the expected result for every tile in the dataset.
    # The test still scans the coordinate table to find all source intervals belonging to each sampled tile,
    # but it only does that for up to 25 samples.

    # Mapping tiles to matrix columns
    # This builds a dictionary mapping each tile’s coordinates to its column position in the tiled matrix.
    # For example:
    # ("chr1", 0, 10_000) -> 0
    # ("chr1", 10_000, 20_000) -> 1
    tile_positions = {
        (str(chromosome), int(start), int(end)): position
        for position, (chromosome, start, end) in enumerate(
            tiled_coordinates.itertuples(index=False, name=None)
        )
    }

    # This loop independently checks whether selected source intervals’ values
    # ended up in the correct output tile column.
    for source_index in sample_indices:
        # Find the selected interval’s tile
        row_index = int(source_index)
        chromosome = str(source_coordinates["Chromosome"].iat[row_index])
        start = int(source_coordinates["Start"].iat[row_index])
        end = int(source_coordinates["End"].iat[row_index])

        # Each source_index is a sampled position in the source coordinate table.
        # row_index is its integer form for pandas’ .iat scalar access.
        # This lines retrieve that interval’s chromosome and start coordinate.
        tile_start = (start // TILE_SIZE) * TILE_SIZE

        tile_end = min(
            tile_start + TILE_SIZE,
            chrom_sizes[chromosome],
        )
        assert tile_start <= start < end <= tile_end

        tile_key = (chromosome, tile_start, tile_end)
        assert tile_key in tile_positions

        target_position = tile_positions[tile_key]
        # Find the source columns that belong in that tile
        # This creates a Boolean mask over all source intervals.
        # A source interval matches only if it is on the same chromosome and is fully contained in the tile.
        source_mask = (
            (source_coordinates["Chromosome"] == chromosome)
            & (source_coordinates["Start"] >= tile_start)
            & (source_coordinates["End"] <= tile_end)
        )
        # This turns the matching rows in the mask into integer positions.
        # These are source matrix column positions, not observation rows.
        source_positions = np.flatnonzero(source_mask.to_numpy())
                # Example from debugger:
                #
                # (Pdb) source_positions    => array([56835, 56836, 56837, 56838, 56839])
                # The numbers 56835–56839 are row positions in source_coordinates, not genomic coordinates
                #
                # (Pdb) p tile_key          => ('chr1', 113670000, 113680000)
                #
                # p source_coordinates.iloc[source_positions][["Chromosome", "Start", "End"]]
                # =>                             Chromosome      Start        End
                # index
                # chr1_113670000_113672000::None       chr1  113670000  113672000
                # chr1_113672000_113674000::None       chr1  113672000  113674000
                # chr1_113674000_113676000::None       chr1  113674000  113676000
                # chr1_113676000_113678000::None       chr1  113676000  113678000
                # chr1_113678000_113680000::None       chr1  113678000  113680000

        # Compare the expected and actual tile values
        # This independently computes the expected tile column: select all observations (:)
        # and the source columns assigned to this tile, then sum across those columns.
        # The result is one value per observation.
        expected_column = large_range_data.X[:, source_positions].sum(axis=1)

        # This selects the corresponding tile column from the result of tile_genome().
        actual_column = tiled.X[:, target_position]

        # This checks that the actual tile values approximately equal the independently calculated sums.
        # _to_dense() handles either sparse or dense storage,
        # and .ravel() makes each result a one-dimensional vector for comparison.
        np.testing.assert_allclose(
            _to_dense(actual_column).ravel(),
            _to_dense(expected_column).ravel(),
        )
