import pyranges1 as pr
from anndata import AnnData
from pandas import DataFrame

from .constants import ANNDATA_COLUMNS, PYRANGES_COLUMNS, COLUMN_MAPPING

class RangeData(AnnData):

    def __init__(self, adata: AnnData) -> None :
        """Create a RangeData object from an AnnData object.

            The input .var must contain either the standard AnnData range columns
            or the PyRanges range columns. The standard AnnData names are renamed
            to the PyRanges names for use inside RangeData. Original matrix is
            saved in obsm.

            Raises:
                ValueError: If .var contains neither set of required range columns.
            """
        var = self.__determine_var_with_pyranges_names(adata)
        self.__initialize_superclass(adata, var)
        self.__preserve_original_matrix(adata)

        # Named BED tracks loaded into this object are stored here.
        # [comment to be deleted] For example, use it like this: range_data.features["peaks"] = read_bed("peaks.bed")
        self.features: dict[str, pr.PyRanges] = {}


    # TODO Create range methods
    # Structure
    # def some_range_operation(self, ...):
    #     transformed_ranges = self._var_ranges.some_pyranges_operation(...)
    #     return self._sync_var_from_var_ranges(transformed_ranges)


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


    def __preserve_original_matrix(self, adata: AnnData):
        if "X_original" not in self.obsm:
            self.obsm["X_original"] = adata.X.copy()


    def __initialize_superclass(self, adata: AnnData, var: DataFrame):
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