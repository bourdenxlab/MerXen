"""Add CCF columns to the tables and transcripts of a SpatialData store.

Only the affected groups are rewritten. Replacements are staged beside the
store and swapped in by rename; the originals are kept until everything has
succeeded, so an error leaves the store as it was. A journal lets the next
holder of the store's write lock do the same after a kill.

All positions are read in the frame of the section itself. Tables and
transcripts that the alignment of a pair moved to the other section's frame
(``*_aligned_nonrigid``) must never be combined with a fit of this section.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

from merxen.ccf_registration.section_map import COLUMN_PREFIX
from merxen.cortical_depth.frames import (
    ALIGNED_ELEMENT_SUFFIX,
    is_aligned_element_key,
)
from merxen.io.points_aggregates import points_parquet_dir
from merxen.io.spatialdata_io import (
    SWAP_JOURNAL_NAME,
    recover_interrupted_swap,
    store_swap_dir,
)
from merxen.io.spatialdata_schema import SOURCE_CELL_ID_COLUMN
from merxen.path_utils import remove_path, write_text_atomic

logger = logging.getLogger(__name__)

# Folder inside the store that carries the region borders and cortical lines,
# so a copied store can still be viewed with its atlas.
STORE_FOLDER = "ccf_registration"


def read_table_obs(store: Path, table: str) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Read the obs frame and x/y positions of one table, not its counts.

    Source tables of some segmentations hold no ``obsm['spatial']``; their
    positions are the centroids of the cell outlines they annotate. The same
    holds for a table that annotates aligned outlines: clustering stores the
    aligned positions in it (also under a native table key), so its positions
    come from the native outlines of the same cells.

    Args:
        store: SpatialData store.
        table: Table key.

    Returns:
        The obs frame and ``(n, 2)`` microns (NaN for a cell without an
        outline), or ``None`` when the table has neither.
    """
    group: Any = zarr.open_group(store, mode="r", use_consolidated=False)[
        f"tables/{table}"
    ]
    obs = ad.io.read_elem(group["obs"])
    region, instance_key = _table_annotation(group)
    is_aligned = is_aligned_element_key(region) or is_aligned_element_key(table)
    if is_aligned or "spatial" not in group.get("obsm", {}):
        return obs, _outline_centroids(store, region, instance_key, obs)
    coordinates = np.asarray(ad.io.read_elem(group["obsm/spatial"]), dtype=np.float64)
    return obs, coordinates[:, :2]


def _table_annotation(group: Any) -> tuple[str | None, str | None]:
    """Return the shapes element and the cell id column a table is linked by."""
    if "spatialdata_attrs" not in group.get("uns", {}):
        return None, None
    attributes = ad.io.read_elem(group["uns/spatialdata_attrs"])
    region, instance_key = attributes.get("region"), attributes.get("instance_key")
    if isinstance(region, (list, tuple, np.ndarray)):
        region = region[0] if len(region) == 1 else None
    return (
        None if region is None else str(region),
        None if instance_key is None else str(instance_key),
    )


def _outline_centroids(
    store: Path, region: str | None, instance_key: str | None, obs: pd.DataFrame
) -> np.ndarray | None:
    """Return the centroids of a table's native shapes, in table order."""
    if region is None or instance_key not in obs:
        return None
    native = region.removesuffix(ALIGNED_ELEMENT_SUFFIX)
    outlines = store / "shapes" / native / "shapes.parquet"
    if not outlines.is_file():
        return None
    shapes = gpd.read_parquet(outlines, columns=["geometry"])
    if not shapes.index.is_unique:
        return None
    centres = shapes.geometry.centroid
    frame = pd.DataFrame({"x": centres.x, "y": centres.y}, index=shapes.index)
    ids = pd.Index(obs[instance_key].to_numpy())
    if not frame.index.isin(ids).any():
        # The same ids can be numbers in one element and text in the other.
        ids, frame.index = ids.astype(str), frame.index.astype(str)
    matched = frame.reindex(ids).to_numpy(np.float64)
    return matched if np.isfinite(matched).any() else None


def table_names(store: Path) -> list[str]:
    """Return the table keys of a store."""
    root: Any = zarr.open_group(store, mode="r", use_consolidated=False)
    return sorted(name for name, _ in root["tables"].groups())


def points_with_ccf_columns(store: Path) -> list[str]:
    """Return the points elements that hold CCF columns.

    Args:
        store: SpatialData store.
    """
    return [
        folder.parent.name
        for folder in sorted(store.glob("points/[!.]*/points.parquet"))
        if any(
            name.startswith(COLUMN_PREFIX)
            for path in folder.glob("*.parquet")
            for name in pq.read_schema(path).names
        )
    ]


def without_ccf_columns(obs: pd.DataFrame) -> pd.DataFrame:
    """Return an obs frame without the columns of this stage, which owns the prefix.

    Args:
        obs: Cell table columns.
    """
    return obs.drop(columns=[c for c in obs if str(c).startswith(COLUMN_PREFIX)])


def copied_ccf_columns(
    store: Path,
    native: str,
    native_obs: pd.DataFrame,
    aligned: str,
    aligned_obs: pd.DataFrame,
) -> pd.DataFrame | None:
    """Return a native table's CCF columns in the cell order of its aligned copy.

    Args:
        store: SpatialData store.
        native: Native table key.
        native_obs: Its obs frame, with the CCF columns.
        aligned: Key of the aligned copy.
        aligned_obs: Its obs frame.

    Returns:
        The columns, or ``None`` when a cell of the copy cannot be found in the
        native table.
    """
    tables: Any = zarr.open_group(store, mode="r", use_consolidated=False)["tables"]
    _, native_key = _table_annotation(tables[native])
    _, copy_key = _table_annotation(tables[aligned])
    if copy_key != native_key:
        # The alignment numbered the cells anew and kept the original ids here.
        copy_key = SOURCE_CELL_ID_COLUMN
    columns = [c for c in native_obs if str(c).startswith(COLUMN_PREFIX)]
    if not columns or native_key not in native_obs or copy_key not in aligned_obs:
        return None
    ids = pd.Index(native_obs[native_key].astype(str))
    if not ids.is_unique:
        return None
    rows = ids.get_indexer(pd.Index(aligned_obs[copy_key].astype(str)))
    if (rows < 0).any():
        return None
    return native_obs[columns].iloc[rows].set_axis(aligned_obs.index)


def replace_store_parts(
    store: Path,
    observations: Mapping[str, pd.DataFrame],
    *,
    points_key: str | None = None,
    point_columns: Callable[[np.ndarray], Mapping[str, np.ndarray]] | None = None,
    stale_points: Sequence[str] = (),
    files: Sequence[Path] = (),
    workers: int = 4,
) -> int:
    """Replace obs frames and add transcript columns, all or nothing.

    The caller holds ``spatialdata_write_lock``, which also undoes a swap that
    was killed part-way.

    Args:
        store: SpatialData store (symlinks resolved).
        observations: New obs frame per table; rows must be unchanged.
        points_key: Points element to extend.
        point_columns: Maps ``(n, 2)`` microns to the new columns.
        stale_points: Points elements that lose their CCF columns, because
            these came from an earlier registration.
        files: Files to keep in the store's ``ccf_registration`` folder, which
            they replace.
        workers: Parquet files processed at a time.

    Returns:
        Number of transcripts written.
    """
    root = zarr.open_group(store, mode="r+", use_consolidated=False)
    written = 0
    staging = store_swap_dir(store)
    staging.mkdir()
    try:
        swaps: list[tuple[Path, Path]] = []
        for index, (table, obs) in enumerate(observations.items()):
            group = zarr.open_group(
                staging / f"table-{index}",
                mode="w",
                zarr_format=root.metadata.zarr_format,
            )
            ad.io.write_elem(group, "obs", obs)
            swaps.append(
                (store / "tables" / table / "obs", staging / f"table-{index}" / "obs")
            )
        if points_key is not None and point_columns is not None:
            source = points_parquet_dir(store, points_key)
            target = staging / "points.parquet"
            written = _rewrite_points(source, target, point_columns, workers)
            swaps.append((source, target))
            logger.info("Added CCF columns to %d transcripts", written)
        for index, key in enumerate(stale_points):
            source = points_parquet_dir(store, key)
            target = staging / f"stale-{index}.parquet"
            _rewrite_points(source, target, None, workers)
            swaps.append((source, target))
            logger.info("Removed the CCF columns of an earlier run from %s", key)
        if files:
            folder = staging / STORE_FOLDER
            folder.mkdir()
            for path in files:
                shutil.copy2(path, folder / path.name)
            swaps.append((store / STORE_FOLDER, folder))
        _swap(store, swaps, staging)
    except BaseException:
        recover_interrupted_swap(store)
        raise
    remove_path(staging)
    return written


def _swap(store: Path, swaps: list[tuple[Path, Path]], staging: Path) -> None:
    """Rename the staged parts into place.

    The journal is complete before the first rename and goes after the last
    step. Until then ``recover_interrupted_swap`` puts every old part back.
    """
    parts = [
        {
            "target": target.relative_to(store).as_posix(),
            "backup": f"backup-{index}",
            "existed": target.exists(),
        }
        for index, (target, _) in enumerate(swaps)
    ]
    journal = staging / SWAP_JOURNAL_NAME
    write_text_atomic(journal, json.dumps({"pid": os.getpid(), "parts": parts}) + "\n")
    for part, (target, new) in zip(parts, swaps, strict=True):
        if part["existed"]:
            os.replace(target, staging / str(part["backup"]))
        os.replace(new, target)
    zarr.consolidate_metadata(store)
    journal.unlink()


def _rewrite_points(
    source: Path,
    target: Path,
    columns: Callable[[np.ndarray], Mapping[str, np.ndarray]] | None,
    workers: int,
) -> int:
    """Copy a parquet folder with new CCF columns, one row group at a time.

    CCF columns that are there already are left out, so without ``columns`` the
    copy has none.
    """
    target.mkdir()
    files = sorted(source.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {source}")

    def extend(path: Path) -> int:
        reader = pq.ParquetFile(path)
        names = reader.schema_arrow.names
        kept = [name for name in names if not name.startswith(COLUMN_PREFIX)]
        writer: pq.ParquetWriter | None = None
        try:
            for index in range(reader.num_row_groups):
                table = reader.read_row_group(index, columns=kept)
                if columns is not None:
                    axes = [table.column(axis).to_numpy() for axis in "xy"]
                    xy = np.column_stack(axes).astype(np.float64)
                    for name, values in columns(xy).items():
                        table = table.append_column(name, pa.array(values))
                if writer is None:
                    codec = reader.metadata.row_group(0).column(0).compression
                    writer = pq.ParquetWriter(
                        target / path.name, table.schema, compression=codec
                    )
                writer.write_table(table, row_group_size=max(1, table.num_rows))
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            shutil.copy2(path, target / path.name)
        rows = int(pq.read_metadata(target / path.name).num_rows)
        if rows != reader.metadata.num_rows:
            raise RuntimeError(f"Transcript count changed while writing {path.name}")
        return rows

    with ThreadPoolExecutor(workers) as pool:
        total = sum(pool.map(extend, files))
    for path in source.iterdir():
        if path.suffix != ".parquet" and path.is_file():
            shutil.copy2(path, target / path.name)
    return total
