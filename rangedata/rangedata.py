from pathlib import Path

import pyranges1 as pr
from anndata import AnnData
from pandas import DataFrame

from .constants import ANNDATA_COLUMNS, PYRANGES_COLUMNS, COLUMN_MAPPING


class RangeData(AnnData):
    """AnnData subclass with genomic interval-aware variables.

        Variable coordinates are normalized to PyRanges column names and represented
        internally as ``_ranges``. The original matrix is retained in
        ``obsm["X_original"]``, and named BED tracks are stored in ``features``.
        """

    def __init__(self, adata: AnnData) -> None :
        """Initialize a RangeData object from an AnnData object.

                Args:
                    adata: Source object whose ``.var`` contains either the standard
                        AnnData range columns or the PyRanges range columns.

                Raises:
                    TypeError: If ``adata.var`` is not a pandas DataFrame.
                    ValueError: If ``adata.var`` contains neither supported set of
                        range columns.
                """
        var_df = self.__determine_var_with_pyranges_names(adata)
        self.__initialize_superclass(adata, var_df)
        self._ranges = pr.PyRanges(var_df)
        self.__preserve_original_matrix(adata)
        self.features: dict[str, pr.PyRanges] = {}


    # TODO Create range methods
    # Structure
    # def some_range_operation(self, ...):
    #     transformed_ranges = self._var_ranges.some_pyranges_operation(...)
    #     return self._sync_var_from_var_ranges(transformed_ranges)


    def load_bed(self, filename: str | Path, key_added: str) -> None:
        """Load a BED file and store its intervals as a named feature track.

            Args:
                filename: Path to the BED file.
                key_added: Name to use for the track in ``self.features``.

            Note:
                If ``key_added`` already exists, its current track is replaced.
            """
        self.features[key_added] = pr.read_bed(Path(filename))


    def __str__(self) -> str:
        """Return a concise summary of this RangeData object."""
        if "X_original" in self.obsm:
            original_shape = " × ".join(
                f"{size:,}" for size in self.obsm["X_original"].shape
            )
        else:
            original_shape = "not stored"

        lines = [
            f"rangedata object with n_obs × n_vars = "
            f"{self.n_obs:,} × {self.n_vars:,}",
            f"    obs: {list(self.obs.columns)}",
            f"    var: {list(self.var.columns)}",
            f"    ranges: {list(self._ranges.columns)}",
            f"    X_original: {original_shape}",
            f"    BED tracks:",
        ]

        if self.features:
            lines.extend(
                f"        {name!r}: {len(ranges):,} intervals"
                for name, ranges in self.features.items()
            )
        else:
            lines.append("        (none)")

        return "\n".join(lines)


    def __repr__(self) -> str:
        """Use the concise summary for interactive and debugging display."""
        return self.__str__()


    def __preserve_original_matrix(self, adata: AnnData) -> None:
        if "X_original" not in self.obsm:
            self.obsm["X_original"] = adata.X.copy()


    def __initialize_superclass(self, adata: AnnData, var: DataFrame) -> None:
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


    @staticmethod
    def __determine_var_with_pyranges_names(adata: AnnData) -> DataFrame:
        """In order to work with one consistent set of column names, this method
        validates and normalizes adata.var’s range-column names."""
        source_var = adata.var

        if not isinstance(source_var, DataFrame):
            raise TypeError(
                "RangeData requires adata.var to be a pandas DataFrame; "
                f"got {type(source_var).__name__}."
            )

        if ANNDATA_COLUMNS.issubset(source_var.columns):
            var = source_var.rename(columns=COLUMN_MAPPING)
        elif PYRANGES_COLUMNS.issubset(source_var.columns):
            var = source_var.copy()
        else:
            raise ValueError(
                f"Input must contain either {ANNDATA_COLUMNS} "
                f"or {PYRANGES_COLUMNS}."
            )

        return var