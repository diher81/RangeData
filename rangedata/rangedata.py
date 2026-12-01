import numpy as np
import pandas as pd
import pyranges1 as pr
from anndata import AnnData

from .constants import ANNDATA_COLUMNS, PYRANGES_COLUMNS, COLUMN_MAPPING

class RangeData(AnnData):

    @property
    def var_ranges(self) -> pr.PyRanges:
        return self._var_ranges.copy()


    def __init__(self, adata: AnnData) -> None :
        """Create a RangeData object from an AnnData object.

            The input .var must contain either the standard AnnData range columns
            or the PyRanges range columns. The standard AnnData names are renamed
            to the PyRanges names for use inside RangeData.

            Raises:
                ValueError: If .var contains neither set of required range columns.
            """
        if ANNDATA_COLUMNS.issubset(adata.var.columns):
            var = adata.var.rename(columns=COLUMN_MAPPING)
        elif PYRANGES_COLUMNS.issubset(adata.var.columns):
            var = adata.var.copy()
        else:
            raise ValueError(
                f"Input must contain either {ANNDATA_COLUMNS} "
                f"or {PYRANGES_COLUMNS}."
            )

        # Initialize the AnnData superclass with the input data.
        super().__init__(
            X=adata.X,
            obs=adata.obs,
            var=var,
            uns=adata.uns,
            obsm=adata.obsm,
            varm=adata.varm,
            layers=adata.layers,
            obsp=adata.obsp,
            varp=adata.varp,
            raw=adata.raw,
        )

        # Build the range representation after AnnData has initialized .var.
        self._var_ranges = self._build_var_ranges(self.var)


    def _build_var_ranges(self, var: pd.DataFrame) -> pr.PyRanges:
        """Build ranges from .var and add IDs for mapping rows back to .var.

        The position column name is chosen to avoid overwriting a column
        already present in var. Its name is stored on self because
        _sync_var_from_var_ranges() needs it later.
        """
        ranges_df = var.copy()

        # This ID maps each range back to its row in the current .var.
        position_column = "_range_position"
        while position_column in ranges_df.columns:
            position_column = f"_{position_column}"

        self._range_position_column = position_column
        ranges_df.insert(0, position_column, range(len(ranges_df)))

        return pr.PyRanges(ranges_df.reset_index(drop=True))


    # TODO this method is not in use yet, but will probably be necessary in the future.
    #  It is AI generated and still needs to be checked
    def _sync_var_from_var_ranges(self, ranges: pr.PyRanges,) -> "RangeData":
        """Return a new RangeData aligned to transformed range results.

        The ranges must retain the position column added by
        _build_var_ranges(). Each value identifies a row in this object's
        .var. The order of the ranges determines the variable order in the
        returned object; omitting rows subsets the variables.

        Range columns overwrite matching columns in .var. Other .var columns
        are preserved. This object is not modified.

        Args:
            ranges: The result of a range operation, such as filtering or sorting.

        Returns:
            A new RangeData whose .var and AnnData variable-aligned data match
            the supplied ranges.

        Raises:
            ValueError: If the position column is missing, contains invalid or
                duplicate positions, or refers to a row outside this object's .var.
        """

        # Work on a separate table; the caller's PyRanges object is not changed.
        ranges_df = ranges.copy().reset_index(drop=True)
        position_column = self._range_position_column

        # These IDs are needed to map each range back to its source row in .var.
        if position_column not in ranges_df.columns:
            raise ValueError(
                f"Range results must retain the {position_column!r} column."
            )

        raw_positions = ranges_df[position_column].to_numpy()

        # AnnData slicing needs integer row positions. Reject values that cannot
        # be converted, as well as values such as 1.5 that would be truncated.
        try:
            positions = raw_positions.astype(np.intp)
        except (TypeError, ValueError) as exc:
            raise ValueError("Range positions must be integers.") from exc

        if not np.array_equal(raw_positions, positions):
            raise ValueError("Range positions must be integers.")

        # This representation requires at most one range per variable.
        if len(np.unique(positions)) != len(positions):
            raise ValueError(
                "Each range must map to a unique variable position."
            )

        # Every ID must refer to a variable in this RangeData object.
        if np.any(positions < 0) or np.any(positions >= self.n_vars):
            raise ValueError("A range position is outside the current .var.")

        # Slicing AnnData keeps X and its other variable-aligned data in step
        # with the selected ranges, in the same order.
        subset = self[:, positions].copy()
        result = type(self)(subset)

        # Copy transformed range columns into .var. Columns not present in the
        # range results remain as they were in the selected .var rows.
        updated_var = result.var.copy()
        for column in ranges_df.columns:
            if column != position_column:
                updated_var[column] = ranges_df[column].to_numpy()

        result.var = updated_var

        # Rebuild ranges from the synchronized .var. This also assigns fresh
        # position IDs for the rows in the returned object.
        result._var_ranges = result._build_var_ranges(result.var)
        return result


    # TODO
    # create x.original
    

    # TODO range methods
    # Structure
    # def some_range_operation(self, ...):
    #     transformed_ranges = self._var_ranges.some_pyranges_operation(...)
    #     return self._sync_var_from_var_ranges(transformed_ranges)


    def __str__(self) -> str:
        """Return a concise, human-readable summary of this RangeData object."""
        return (
            f"rangedata object with n_obs × n_vars = "
            f"{self.n_obs} × {self.n_vars}\n"
            f"    obs: {list(self.obs.columns)}\n"
            f"    var: {list(self.var.columns)}\n"
        )


    def __repr__(self) -> str:
        """Use the concise summary for interactive and debugging display."""
        return self.__str__()