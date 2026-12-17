from os import PathLike
from collections.abc import Mapping, Hashable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pyranges1 as pr
import numpy as np
import pandas as pd
from anndata import AnnData
from pandas import DataFrame
from scipy import sparse

from .constants import _ANNDATA_COLUMNS, _PYRANGES_COLUMNS, _COLUMN_MAPPING, _RANGE_COLUMNS


class RangeData(AnnData):
    """AnnData subclass with genomic interval-aware variables.

    ``.var`` is the source of truth for variable order and contains PyRanges-style
    coordinate columns. ``_ranges`` is a PyRanges representation of those
    coordinates. The original matrix is retained in ``obsm['X_original']``.
    Named BED tracks are stored in ``features``.

    ``tile_genome`` aggregates non-overlapping source bins into fixed-size tiles.
    It cannot split source-bin counts among smaller tiles; use read/fragment-level
    data to create a finer-resolution matrix.
    """

    def __init__(self, adata: AnnData) -> None :
        """Initialize from an AnnData whose ``.var`` contains genomic ranges.

        Accepted range columns are the configured AnnData-style columns or the
        PyRanges-style ``Chromosome``, ``Start``, and ``End`` columns.
        """
        if not isinstance(adata, AnnData):
            raise TypeError(
                "RangeData must be initialized from an AnnData object; "
                f"got {type(adata).__name__}."
            )
        if adata.X is None:
            raise ValueError("RangeData requires a non-empty AnnData.X matrix.")

        var_df = self._determine_var_with_pyranges_names(adata)
        self._initialize_superclass(adata, var_df)
        self._ranges = pr.PyRanges(var_df.loc[:, list(_RANGE_COLUMNS)].copy())
        self._preserve_original_matrix(adata)
        self.features: dict[str, pr.PyRanges] = {}


    def tile_genome(
            self,
            chrom_sizes: Mapping[str, int],
            tile_size: int,
    ) -> "RangeData":
        """Aggregate aligned, non-overlapping bins into fixed-size genome tiles.

        Args:
            chrom_sizes: Mapping from chromosome names to chromosome lengths in
                base pairs, for the same assembly and naming convention as ``.var``.
            tile_size: Positive tile width in base pairs.

        Returns:
            A new ``RangeData`` with one variable per generated tile. Source
            columns contained within a tile are summed. Tiles without source bins
            receive zero values.

        Raises:
            TypeError: If ``chrom_sizes`` is not a mapping or ``tile_size`` is not
                an integer.
            ValueError: If the tile size is not positive, source bins overlap,
                or a source bin is not wholly contained in exactly one tile.

        Notes:
            The aggregation assumes each source feature is a non-overlapping bin.
            The original ``X`` is retained in ``obsm['X_original']`` as provenance;
            its feature axis is not changed to the tiled axis. Layers are aggregated
            in the same way as ``X``. ``.varm``, ``.varp``, and ``.raw`` are not
            transferred because they refer to the original feature axis. ``.uns``
            is copied as opaque metadata, so any entries that refer to original
            variables should be cleared or recomputed by the caller.
        """
        if not isinstance(chrom_sizes, Mapping):
            raise TypeError(
                "chrom_sizes must be a mapping of chromosome names to lengths."
            )
        if isinstance(tile_size, (bool, np.bool_)) or not isinstance(
                tile_size, (int, np.integer)
        ):
            raise TypeError("tile_size must be an integer number of base pairs.")
        if tile_size <= 0:
            raise ValueError("tile_size must be greater than zero.")

        # pr.tile_genome creates the output intervals; this method separately
        # constructs the mapping used to transform X and the layers.
        target_ranges = pr.tile_genome(dict(chrom_sizes), tile_size=int(tile_size))
        target_df = pd.DataFrame(target_ranges).loc[
            :, list(_RANGE_COLUMNS)
        ].reset_index(drop=True)

        # .var row order is the same as the feature-column order of X. Use it as
        # the source of truth rather than relying on PyRanges' internal row order.
        source_df = self.var.loc[:, list(_RANGE_COLUMNS)].reset_index(drop=True)
        source_to_target = self._create_source_to_target_mapping(
            source_ranges=source_df,
            target_ranges=target_df,
        )

        n_target_bins = len(target_df)
        X_new = self._aggregate_matrix_by_bins(
            X=self.X,
            source_to_target=source_to_target,
            n_target_bins=n_target_bins,
        )
        layers_new = {
            name: self._aggregate_matrix_by_bins(
                X=layer,
                source_to_target=source_to_target,
                n_target_bins=n_target_bins,
            )
            for name, layer in self.layers.items()
            if name is not None
        }

        target_var = target_df.copy()
        target_var.index = pd.Index(
            [
                f"{chrom}:{start}-{end}"
                for chrom, start, end in target_var.loc[
                :, list(_RANGE_COLUMNS)
            ].itertuples(index=False, name=None)
            ],
            name="range",
        )
        if not target_var.index.is_unique:
            raise ValueError("Generated tile identifiers are not unique.")

        # Materialize backed obs tables; normal in-memory AnnData already has a DataFrame.
        obs_new = self.obs.copy()
        if not isinstance(obs_new, pd.DataFrame):
            obs_new = obs_new.to_memory()

        # AnnData can hold heterogeneous dense/sparse array containers here. Its
        # constructor stubs are narrower than the runtime-supported mappings.
        obsm_new: dict[str, Any] = {
            key: deepcopy(value) for key, value in self.obsm.items()
        }
        if "X_original" not in obsm_new:
            obsm_new["X_original"] = self.X.copy()
        obsp_new: dict[str, Any] = {
            key: deepcopy(value) for key, value in self.obsp.items()
        }

        uns_new = deepcopy(self.uns)
        uns_new["rangedata_tiling"] = {
            "tile_size": int(tile_size),
            "chrom_sizes": dict(chrom_sizes),
            "n_source_bins": int(self.n_vars),
            "n_target_bins": int(n_target_bins),
        }

        tiled_adata = AnnData(
            X=X_new,
            obs=obs_new,
            var=target_var,
            uns=uns_new,
            obsm=obsm_new,
            layers=layers_new,
            obsp=obsp_new,
        )
        tiled = RangeData(tiled_adata)
        tiled.features = self.features.copy()
        return tiled


    def load_bed(self, filename: str | Path, key_added: str) -> None:
        """Load a BED file and store its intervals under ``key_added``.

        If that key already exists, the existing track is replaced.
        """
        self.features[key_added] = pr.read_bed(Path(filename))


    def __getitem__(self, index: Any) -> "RangeData":
        """Return a range-aware subset, rebuilding ``_ranges`` from subset ``.var``.

        The returned object is materialized through ``RangeData`` so custom
        attributes remain available. Named BED tracks are genome-level annotations
        and are therefore carried over unchanged.
        """
        subset = super().__getitem__(index)
        result = RangeData(subset)
        result.features = self.features.copy()
        return result


    def copy(self, filename: str | PathLike[str] | None = None) -> "RangeData":
        """Return a copy that retains RangeData-specific attributes."""
        copied_adata = super().copy(filename=filename)
        result = RangeData(copied_adata)
        result.features = self.features.copy()
        return result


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


    def _preserve_original_matrix(self, adata: AnnData) -> None:
        """Store the input matrix unless an original matrix is already present."""
        if "X_original" not in self.obsm:
            self.obsm["X_original"] = adata.X.copy()


    def _initialize_superclass(self, adata: AnnData, var: DataFrame) -> None:
        obs = adata.obs.copy()
        if not isinstance(obs, pd.DataFrame):
            obs = obs.to_memory()

        layers = {
            name: layer
            for name, layer in adata.layers.items()
            if name is not None
        }
        obsm: dict[str, Any] = {key: value for key, value in adata.obsm.items()}
        varm: dict[str, Any] = {key: value for key, value in adata.varm.items()}
        obsp: dict[str, Any] = {key: value for key, value in adata.obsp.items()}
        varp: dict[str, Any] = {key: value for key, value in adata.varp.items()}
        super().__init__(
            X=adata.X,
            obs=obs,
            var=var,
            uns=adata.uns,
            obsm=obsm,
            varm=varm,
            layers=layers,
            obsp=obsp,
            varp=varp,
        )
        if adata.raw is not None:
            self.raw = adata.raw.to_adata()


    @staticmethod
    def _determine_var_with_pyranges_names(adata: AnnData) -> DataFrame:
        """In order to work with one consistent set of column names, this method
        validates and normalizes adata.var’s range-column names."""
        source_var = adata.var

        if not isinstance(source_var, DataFrame):
            raise TypeError(
                "RangeData requires adata.var to be a pandas DataFrame; "
                f"got {type(source_var).__name__}."
            )

        if _ANNDATA_COLUMNS.issubset(source_var.columns):
            var = source_var.rename(columns=_COLUMN_MAPPING)
        elif _PYRANGES_COLUMNS.issubset(source_var.columns):
            var = source_var.copy()
        else:
            raise ValueError(
                f"Input must contain either {_ANNDATA_COLUMNS} "
                f"or {_PYRANGES_COLUMNS}."
            )

        missing = set(_RANGE_COLUMNS).difference(var.columns)
        if missing:
            raise ValueError(
                "Normalized .var is missing required PyRanges columns: "
                f"{sorted(missing)}. Check COLUMN_MAPPING."
            )
        return var


    @staticmethod
    def _create_source_to_target_mapping(
            source_ranges: pd.DataFrame,
            target_ranges: pd.DataFrame,
    ) -> np.ndarray:
        """Map each source-bin row to its containing target-bin row.

        Returned values are positional indices into the original ``target_ranges``
        order, so they can be used directly as output matrix-column indices.
        """
        for name, ranges in (
                ("source_ranges", source_ranges),
                ("target_ranges", target_ranges),
        ):
            missing = set(_RANGE_COLUMNS).difference(ranges.columns)
            if missing:
                raise ValueError(
                    f"{name} is missing required columns: {sorted(missing)}."
                )

        source = source_ranges.loc[:, list(_RANGE_COLUMNS)].reset_index(drop=True)
        target = target_ranges.loc[:, list(_RANGE_COLUMNS)].reset_index(drop=True)

        source_starts = source["Start"].to_numpy(dtype=np.int64)
        source_ends = source["End"].to_numpy(dtype=np.int64)
        if np.any(source_starts >= source_ends):
            raise ValueError("Every source interval must have Start < End.")

        # Binning assumes that source variables are non-overlapping genomic bins.
        for chromosome, group in source.groupby("Chromosome", sort=False):
            ordered = group.sort_values(["Start", "End"])
            starts = ordered["Start"].to_numpy(dtype=np.int64)
            ends = ordered["End"].to_numpy(dtype=np.int64)
            if len(starts) > 1:
                furthest_end = np.maximum.accumulate(ends)[:-1]
                if np.any(starts[1:] < furthest_end):
                    raise ValueError(
                        "Source intervals overlap on chromosome "
                        f"{chromosome!r}; tile aggregation expects non-overlapping bins."
                    )

        # Keep each target's positional index from the supplied target dataframe.
        # groupby(sort=False) and retaining group.index avoid chromosome reordering.
        target_by_chromosome: dict[
            Hashable, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for chromosome, group in target.groupby("Chromosome", sort=False):
            target_starts = group["Start"].to_numpy(dtype=np.int64)
            target_ends = group["End"].to_numpy(dtype=np.int64)
            target_positions = group.index.to_numpy(dtype=np.int64)

            order = np.argsort(target_starts, kind="stable")
            target_starts = target_starts[order]
            target_ends = target_ends[order]
            target_positions = target_positions[order]

            if np.any(target_starts >= target_ends):
                raise ValueError(
                    f"Every target interval must have Start < End on {chromosome!r}."
                )
            if len(target_starts) > 1:
                furthest_end = np.maximum.accumulate(target_ends)[:-1]
                if np.any(target_starts[1:] < furthest_end):
                    raise ValueError(
                        f"Target intervals overlap on chromosome {chromosome!r}."
                    )

            target_by_chromosome[chromosome] = (
                target_starts,
                target_ends,
                target_positions,
            )

        mapping = np.empty(len(source), dtype=np.int64)
        source_rows = source.itertuples(index=False, name=None)

        for source_index, (chromosome, start, end) in enumerate(source_rows):
            if chromosome not in target_by_chromosome:
                raise ValueError(
                    f"No target tiles found for chromosome {chromosome!r}."
                )

            starts, ends, target_positions = target_by_chromosome[chromosome]
            candidate = int(np.searchsorted(starts, start, side="right") - 1)

            if (
                    candidate < 0
                    or start < starts[candidate]
                    or end > ends[candidate]
            ):
                raise ValueError(
                    "Source interval is not wholly contained in one target tile: "
                    f"{chromosome}:{start}-{end}. This can occur when target tiles "
                    "are smaller than source bins or their boundaries do not align."
                )

            mapping[source_index] = target_positions[candidate]

        return mapping


    @staticmethod
    def _aggregate_matrix_by_bins(
            X: Any,
            source_to_target: np.ndarray,
            n_target_bins: int,
    ) -> Any:
        """Sum matrix columns assigned to the same target bin.

        Supports dense NumPy arrays and SciPy sparse matrices/arrays.
        """
        if getattr(X, "ndim", None) != 2:
            raise ValueError("X must be a two-dimensional matrix.")

        source_to_target = np.asarray(source_to_target, dtype=np.int64)
        n_source_bins = len(source_to_target)
        if X.shape[1] != n_source_bins:
            raise ValueError(
                "The number of X columns must match the number of source bins; "
                f"got {X.shape[1]} columns and {n_source_bins} mappings."
            )
        if n_target_bins < 0:
            raise ValueError("n_target_bins cannot be negative.")
        if n_source_bins and (
                np.any(source_to_target < 0)
                or np.any(source_to_target >= n_target_bins)
        ):
            raise ValueError("source_to_target contains an invalid target index.")

        is_integer = np.issubdtype(X.dtype, np.integer) or np.issubdtype(
            X.dtype, np.bool_
        )
        mapping_dtype = np.int64 if is_integer else X.dtype
        membership = sparse.csr_matrix(
            (
                np.ones(n_source_bins, dtype=mapping_dtype),
                (np.arange(n_source_bins, dtype=np.int64), source_to_target),
            ),
            shape=(n_source_bins, n_target_bins),
        )

        if sparse.issparse(X):
            return X @ membership

        dense_X = np.asarray(X)
        output_dtype = (
            np.result_type(dense_X.dtype, np.int64)
            if is_integer
            else dense_X.dtype
        )
        aggregated = np.zeros(
            (dense_X.shape[0], n_target_bins),
            dtype=output_dtype,
        )
        np.add.at(aggregated.T, source_to_target, dense_X.T)
        return aggregated


__all__ = ["RangeData"]

