"""Zarr read/write and SpatialData V2 format conversion."""

# ruff: noqa: E402

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

os.environ["MPLCONFIGDIR"] = "./tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

import dask.dataframe as dd
import numpy as np
import pandas as pd
import spatialdata as sd
import zarr
from pandas.api.types import is_unsigned_integer_dtype
from spatialdata.models import PointsModel, ShapesModel, TableModel
from spatialdata.transformations import get_transformation

from merxen.io.spatialdata_schema import (
    INSTANCE_ID_COLUMN,
    LEGACY_PROSEG_MASK_ASSIGNMENT_COLUMN,
    MERXEN_SCHEMA_ATTR,
    MERXEN_SCHEMA_VERSION,
    ORIGINAL_ID_NAMESPACE,
    PROSEG_ASSIGNMENT_COLUMN,
    PROSEG_GEOMETRY_ASSIGNMENT_COLUMN,
    PROSEG_ID_NAMESPACE,
    PROSEG_INTERNAL_ID_COLUMN,
    SOURCE_CELL_ID_COLUMN,
    TRANSCRIPT_ID_COLUMN,
    SpatialDataContractError,
    canonical_instance_series,
    choose_primary_points_key,
    register_segmentation_branch,
    stamp_merxen_schema,
    validate_merxen_schema,
    with_stable_transcript_ids,
)
from merxen.io.transcript_io import first_existing_col
from merxen.memory import force_release, log_status
from merxen.path_utils import remove_path, write_text_atomic

logger = logging.getLogger(__name__)

_ELEMENT_TYPE_ALIASES = {
    "image": "images",
    "images": "images",
    "label": "labels",
    "labels": "labels",
    "point": "points",
    "points": "points",
    "shape": "shapes",
    "shapes": "shapes",
    "table": "tables",
    "tables": "tables",
}


def spatialdata_write_lock_path(zarr_path: Path | str) -> Path:
    """Return the shared MerXen writer lock path beside the real store.

    Every path that reaches one store must map to one lock file, or concurrent
    writers are not serialized. Nextflow stages a store into each task's work
    directory as a symlink (some modules add a second hop), so a lock derived
    from the unresolved path would sit beside each task's own symlink. The
    path is therefore made absolute and every symlink in it is resolved before
    the lock name is derived. A store that does not exist yet resolves through
    its existing ancestors, so it gets the lock it keeps once written.

    Args:
        zarr_path: SpatialData Zarr path, possibly relative or through symlinks.

    Returns:
        ``<real store path>.merxen-write.lock``.
    """
    store_path = Path(zarr_path).resolve()
    return store_path.with_name(f"{store_path.name}.merxen-write.lock")


_HELD_WRITE_LOCKS = threading.local()


def _write_locks_held_by_this_thread() -> set[Path]:
    held: set[Path] | None = getattr(_HELD_WRITE_LOCKS, "lock_paths", None)
    if held is None:
        held = set()
        _HELD_WRITE_LOCKS.lock_paths = held
    return held


@contextmanager
def spatialdata_write_lock(zarr_path: Path | str) -> Iterator[Path]:
    """Serialize all additive MerXen writes to one SpatialData store.

    The lock deliberately lives beside the real Zarr (symlinks resolved) so it
    is visible to every process and cluster node that can mutate the shared
    store, whichever staged or symlinked path each one was given. Callers must
    acquire it before reading SpatialData and retain it until persistence is
    complete, preventing a stale read/modify/write cycle from dropping columns
    written by another terminal analysis.

    The lock is not re-entrant: it is an ``flock`` on a file opened per call,
    and a second open of that file conflicts with the first even in the same
    process. A nested acquisition by the thread that already holds it would
    therefore wait forever, so it raises instead. Helpers that run under a
    caller's lock take the open store and do not lock again.

    Args:
        zarr_path: SpatialData Zarr whose table or elements will be updated.

    Yields:
        The store-adjacent lock path while the exclusive lock is held.

    Raises:
        RuntimeError: If this thread already holds the lock for the store.
    """
    lock_path = spatialdata_write_lock_path(zarr_path)
    held = _write_locks_held_by_this_thread()
    if lock_path in held:
        raise RuntimeError(
            f"This thread already holds the SpatialData write lock {lock_path}; "
            "taking it again would deadlock. Pass the open store to a helper "
            "that does not take the lock."
        )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        held.add(lock_path)
        try:
            # No other locked writer is running, so any element replacement left
            # half done was cut off; roll it back before the caller reads.
            recover_interrupted_element_writes(Path(zarr_path).resolve())
            yield lock_path
        finally:
            held.discard(lock_path)
            fcntl.flock(handle, fcntl.LOCK_UN)


def remove_root_attr(zarr_path: Path | str, key: str) -> bool:
    """Remove one root attribute of an existing store, keeping all others.

    A step that records a fingerprint of what it wrote in a root attribute
    removes it before its first write, so a run cut off part-way leaves no
    record that a later run with the same inputs would take for done. The
    caller holds the store's write lock.

    Args:
        zarr_path: An existing Zarr group (for example a SpatialData store).
        key: Root attribute name.

    Returns:
        True when the attribute was there.
    """
    # Default use_consolidated: passing False would drop the root
    # consolidated_metadata on write.
    group = zarr.open_group(str(zarr_path), mode="a")
    if key not in group.attrs:
        return False
    del group.attrs[key]
    return True


def write_spatialdata_zarr(
    sdata_obj: Any,
    path: Path,
    *,
    overwrite: bool | None = None,
) -> None:
    """Write a SpatialData object with optional overwrite semantics."""
    kwargs: dict[str, Any] = {}
    if overwrite is not None:
        kwargs["overwrite"] = overwrite
    sdata_obj.write(path, **kwargs)


def write_or_replace_element(
    sdata_obj: Any,
    key: str,
    element_type: str,
    value: Any,
    *,
    overwrite: bool = True,
) -> bool:
    """Add or replace one SpatialData element and persist only that element.

    The helper deliberately avoids deleting the on-disk element before writing a
    replacement. SpatialData's own ``write_element(..., overwrite=True)`` keeps
    that policy localized to the element writer and avoids the data-loss window
    from an explicit delete-then-write sequence.

    A replacement of a stored element moves the old one aside as a hidden
    ``.<key>.merxen-backup-*`` (named in a ``.<key>.merxen-replacing.json``
    journal) until the new one is written. A writer killed in between leaves
    both, and the next write of the element (or the next
    :func:`spatialdata_write_lock` on the store) puts the old element back
    (:func:`recover_interrupted_element_writes`).
    """
    store_path = getattr(sdata_obj, "path", None)
    normalized_type = _ELEMENT_TYPE_ALIASES.get(str(element_type).lower())
    if store_path is not None and normalized_type is not None:
        recover_interrupted_element_writes(
            Path(store_path), element_type=normalized_type, element_key=str(key)
        )
    container = _get_element_container(sdata_obj, element_type)
    element_key = str(key)
    exists = element_key in container
    if exists and not overwrite:
        return False

    try:
        container[element_key] = value
    except Exception:
        if not exists or not overwrite:
            raise
        # Some container implementations reject direct replacement. Remove only
        # the in-memory mapping entry; do not delete the existing on-disk data.
        del container[element_key]
        container[element_key] = value

    write_element = getattr(sdata_obj, "write_element", None)
    if callable(write_element):
        write_overwrite = exists
        try:
            write_element(element_key, overwrite=write_overwrite)
        except ValueError as exc:
            if not (overwrite and _can_retry_element_overwrite(exc)):
                raise
            logger.warning(
                "SpatialData write_element(overwrite=%s) failed for %s; "
                "retrying with a recoverable element backup.",
                write_overwrite,
                element_key,
            )
            if not _write_element_with_recoverable_backup(
                sdata_obj,
                element_key,
                element_type,
            ):
                _delete_element_from_disk_or_path(
                    sdata_obj,
                    element_key,
                    element_type,
                )
                write_element(element_key, overwrite=False)
        if _ELEMENT_TYPE_ALIASES.get(str(element_type).lower()) == "labels":
            _deduplicate_written_labels(sdata_obj, element_key)
    else:
        path = getattr(sdata_obj, "path", None)
        write = getattr(sdata_obj, "write", None)
        if path is not None and callable(write):
            write_spatialdata_zarr(sdata_obj, Path(path), overwrite=True)

    return True


def _write_element_with_recoverable_backup(
    sdata_obj: Any,
    element_key: str,
    element_type: str,
) -> bool:
    """Replace a local element while retaining the old store until success."""
    path = getattr(sdata_obj, "path", None)
    normalized = _ELEMENT_TYPE_ALIASES.get(str(element_type).lower())
    write_element = getattr(sdata_obj, "write_element", None)
    if path is None or normalized is None or not callable(write_element):
        return False

    element_path = Path(path) / normalized / element_key
    if not element_path.exists():
        return False
    backup_path = element_path.parent / (
        f".{element_key}{_ELEMENT_BACKUP_INFIX}{uuid.uuid4().hex}"
    )
    # Written before the old element moves: only a replacement with a journal
    # is rolled back, so a backup an older MerXen left (possibly half deleted)
    # is never restored over a complete element.
    journal = _replace_journal_path(element_path)
    write_text_atomic(
        journal,
        json.dumps({"backup": backup_path.name, "pid": os.getpid()}) + "\n",
    )
    os.replace(element_path, backup_path)
    try:
        write_element(element_key, overwrite=False)
    except Exception:
        _discard_element_path(element_path)
        os.replace(backup_path, element_path)
        journal.unlink(missing_ok=True)
        _reconsolidate_metadata(sdata_obj, element_key, raise_errors=False)
        raise
    # The backup leaves its name (one rename) before the journal goes, and is
    # deleted after: a kill at any point leaves either the journal and the
    # complete backup, or a discard that recovery deletes.
    discard = _discard_name(backup_path)
    os.replace(backup_path, discard)
    journal.unlink()
    remove_path(discard)
    # write_element consolidated the root metadata while the hidden backup group still
    # existed; without this the root zarr.json keeps entries for the deleted backup.
    _reconsolidate_metadata(sdata_obj, element_key, raise_errors=True)
    return True


_ELEMENT_BACKUP_INFIX = ".merxen-backup-"
_ELEMENT_DISCARD_INFIX = ".merxen-discard-"
_REPLACE_JOURNAL_SUFFIX = ".merxen-replacing.json"
_ELEMENT_TYPE_DIRS = ("images", "labels", "points", "shapes", "tables")


def _replace_journal_path(element_path: Path) -> Path:
    """``<type>/.<key>.merxen-replacing.json``: names the backup in progress."""
    return element_path.with_name(f".{element_path.name}{_REPLACE_JOURNAL_SUFFIX}")


def _discard_name(path: Path) -> Path:
    return path.with_name(f".{path.name}{_ELEMENT_DISCARD_INFIX}{uuid.uuid4().hex}")


def _discard_element_path(path: Path) -> None:
    """Delete an element folder in a way a kill cannot leave half done.

    The folder is renamed (one atomic step) to a hidden
    ``.<name>.merxen-discard-*`` sibling and then deleted; a deletion cut off
    part-way leaves only the discard, which recovery deletes.
    """
    if not path.exists() and not path.is_symlink():
        return
    discard = _discard_name(path)
    os.replace(path, discard)
    remove_path(discard)


def _discard_owner(name: str) -> str | None:
    """Element key of a ``.<name>.merxen-discard-*`` folder, else ``None``.

    ``<name>`` is the element itself or its backup
    (``.<key>.merxen-backup-*``).
    """
    if not name.startswith("."):
        return None
    position = name.rfind(_ELEMENT_DISCARD_INFIX)
    if position <= 1:
        return None
    inner = name[1:position]
    if inner.startswith(".") and _ELEMENT_BACKUP_INFIX in inner:
        return inner[1 : inner.rfind(_ELEMENT_BACKUP_INFIX)]
    return inner


def _restore_from_journal(type_dir: Path, key: str, journal: Path) -> bool:
    """Put back the backup a journal names; return whether one was there."""
    try:
        backup_name = json.loads(journal.read_text())["backup"]
    except (OSError, ValueError, KeyError, TypeError):
        backup_name = None
    is_own_backup = (
        isinstance(backup_name, str)
        and Path(backup_name).name == backup_name
        and backup_name.startswith(f".{key}{_ELEMENT_BACKUP_INFIX}")
    )
    if not is_own_backup:
        raise RuntimeError(
            f"{journal} does not name a backup of {key}; check {type_dir / key} "
            "and delete the journal before running again"
        )
    backup = type_dir / str(backup_name)
    restored = backup.exists()
    if restored:
        _discard_element_path(type_dir / key)
        os.replace(backup, type_dir / key)
    journal.unlink()
    return restored


def recover_interrupted_element_writes(
    zarr_path: Path | str,
    *,
    element_type: str | None = None,
    element_key: str | None = None,
) -> list[str]:
    """Roll back element replacements that a killed writer left half done.

    :func:`write_or_replace_element` replaces a stored element in steps: it
    writes a journal (``<type>/.<key>.merxen-replacing.json``) naming the
    backup, moves the element aside as that backup
    (``<type>/.<key>.merxen-backup-*``), writes the new element, and then
    removes the backup and the journal. A journal still there means the writer
    stopped part-way, so the element beside it may be missing, partly written,
    or complete but never confirmed. Its backup is always put back: the old
    element is complete, and the step that was replacing it sees the old state
    and writes again. Leftover ``.merxen-discard-*`` folders (a deletion cut
    off part-way) are deleted. Backups without a journal (left by MerXen
    versions before the journal) are not touched. A call for the whole store
    also undoes an interrupted swap (:func:`recover_interrupted_swap`).

    Call it with the store's write lock held (:func:`spatialdata_write_lock`
    does) or for the element about to be written, so that no running writer's
    backup is taken for a leftover.

    Args:
        zarr_path: The SpatialData store.
        element_type: Only this element type (default: all).
        element_key: Only this element (default: all).

    Returns:
        ``"<type>/<key>"`` of each element put back.

    Raises:
        RuntimeError: If a journal does not name a backup of its element.
    """
    store = Path(zarr_path)
    if element_type is not None:
        types: tuple[str, ...] = (_ELEMENT_TYPE_ALIASES[element_type.lower()],)
    else:
        types = _ELEMENT_TYPE_DIRS
    if element_type is None and element_key is None:
        # Only for the whole store, which needs the lock: without it, the
        # folder could belong to a swap that is still running.
        recover_interrupted_swap(store)
    restored: list[str] = []
    for type_name in types:
        type_dir = store / type_name
        if not type_dir.is_dir():
            continue
        journals: list[tuple[str, Path]] = []
        for entry in sorted(type_dir.iterdir()):
            name = entry.name
            owner = _discard_owner(name)
            if owner is not None:
                if element_key is None or owner == element_key:
                    remove_path(entry)
                continue
            if name.startswith(".") and f"{_REPLACE_JOURNAL_SUFFIX}.tmp-" in name:
                entry.unlink(missing_ok=True)  # a journal write cut off
                continue
            if name.startswith(".") and name.endswith(_REPLACE_JOURNAL_SUFFIX):
                key = name[1 : -len(_REPLACE_JOURNAL_SUFFIX)]
                if element_key is None or key == element_key:
                    journals.append((key, entry))
        for key, journal in journals:
            if _restore_from_journal(type_dir, key, journal):
                restored.append(f"{type_name}/{key}")
    if restored:
        message = (
            f"A writer of {store.name} was interrupted while replacing "
            f"{', '.join(restored)}; restored the previous version"
        )
        logger.warning(message)
        log_status(message)
        _rewrite_consolidated_metadata_at(store)
    return restored


SWAP_JOURNAL_NAME: Final = "journal.json"


def store_swap_dir(zarr_path: Path | str) -> Path:
    """Return the hidden folder beside a store that stages a swap of its parts.

    A step that replaces several parts of a store at once (the CCF
    registration) builds the new parts there and renames them into place. The
    name is fixed because the store's write lock allows one writer: whoever
    holds the lock and finds the folder knows that its writer was interrupted.

    Args:
        zarr_path: The store.

    Returns:
        ``.<real store name>.merxen-swap`` beside the real store.
    """
    store = Path(zarr_path).resolve()
    return store.with_name(f".{store.name}.merxen-swap")


def _read_swap_journal(journal: Path) -> list[tuple[Path, str, bool]]:
    """Return ``(target in the store, backup name, existed)`` of each part."""
    try:
        parts = [
            (Path(part["target"]), str(part["backup"]), bool(part["existed"]))
            for part in json.loads(journal.read_text())["parts"]
        ]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(
            f"{journal} is unreadable; check the store beside it and delete the "
            "folder before running again"
        ) from error
    for target, backup, _ in parts:
        if target.is_absolute() or ".." in target.parts or Path(backup).name != backup:
            raise RuntimeError(f"{journal} names a path outside its store: {target}")
    return parts


def recover_interrupted_swap(zarr_path: Path | str) -> list[str]:
    """Undo a swap of store parts that an interrupted writer left half done.

    The writer lists each part, its backup and whether the part existed in a
    journal in :func:`store_swap_dir` before its first rename, and deletes the
    journal after its last step. With a journal, every part goes back to its
    old version; without one the store was never changed (or is complete) and
    only the folder is deleted. An interrupted recovery can be repeated.

    Call it with the store's write lock held (:func:`spatialdata_write_lock`
    does).

    Args:
        zarr_path: The store.

    Returns:
        The parts put back or removed, as paths in the store.

    Raises:
        RuntimeError: If the journal is damaged; nothing is changed then.
    """
    store = Path(zarr_path).resolve()
    staging = store_swap_dir(store)
    if not staging.is_dir():
        return []
    journal = staging / SWAP_JOURNAL_NAME
    restored: list[str] = []
    if journal.is_file() and store.is_dir():
        for name, backup_name, existed in reversed(_read_swap_journal(journal)):
            target, backup = store / name, staging / backup_name
            if existed and not backup.exists():
                continue  # Not reached by the swap, or put back already.
            if not target.parent.is_dir():
                continue  # Its element was deleted since; nothing to repair.
            if target.exists():
                os.replace(target, staging / f"discard-{uuid.uuid4().hex}")
            elif not existed:
                continue
            if existed:
                os.replace(backup, target)
            restored.append(name.as_posix())
        _rewrite_consolidated_metadata_at(store)
        journal.unlink()
    if restored:
        message = (
            f"A writer of {store.name} was interrupted while replacing "
            f"{', '.join(restored)}; restored the previous version"
        )
        logger.warning(message)
        log_status(message)
    remove_path(staging)
    return restored


def _rewrite_consolidated_metadata_at(store: Path) -> None:
    """Refresh a store's consolidated metadata, if it keeps any, from disk."""
    from spatialdata._io.io_zarr import _write_consolidated_metadata

    group = zarr.open_group(str(store), mode="r")
    if getattr(group.metadata, "consolidated_metadata", None):
        _write_consolidated_metadata(store)


def _reconsolidate_metadata(
    sdata_obj: Any,
    element_key: str,
    *,
    raise_errors: bool,
) -> None:
    """Rewrite consolidated metadata after a backup removal or a metadata fix."""
    has_consolidated = getattr(sdata_obj, "has_consolidated_metadata", None)
    write_consolidated = getattr(sdata_obj, "write_consolidated_metadata", None)
    if not callable(has_consolidated) or not callable(write_consolidated):
        return
    try:
        if has_consolidated():
            write_consolidated()
    except Exception:
        if raise_errors:
            raise
        logger.warning(
            "Could not re-consolidate SpatialData metadata after restoring %s.",
            element_key,
            exc_info=True,
        )


def _deduplicate_written_labels(sdata_obj: Any, element_key: str) -> None:
    """Drop the ``ome.labels`` repeat that ome-zarr adds when a label is rewritten."""
    path = getattr(sdata_obj, "path", None)
    if path is None:
        return
    removed = deduplicate_ome_labels_metadata(path)
    if removed:
        logger.debug(
            "Removed %d repeated ome.labels entries after writing %s.",
            len(removed),
            element_key,
        )
        # write_element consolidated the root metadata with the repeated list.
        _reconsolidate_metadata(sdata_obj, element_key, raise_errors=True)


def deduplicate_ome_labels_metadata(
    zarr_path: Path | str,
    *,
    dry_run: bool = False,
) -> list[str]:
    """Drop repeated names from the labels group's OME ``labels`` list.

    ome-zarr's label writer appends the element name to this list on every
    write, so each replacement of a stored label used to add another copy. The
    first occurrence of each name is kept, so the list order is otherwise
    unchanged. Only the ``labels`` group metadata is rewritten; the caller is
    responsible for refreshing consolidated metadata in the root group.

    Args:
        zarr_path: SpatialData Zarr store whose ``labels`` group to check.
        dry_run: Report the repeated entries without rewriting the metadata.

    Returns:
        The repeated entries that were removed (or, with ``dry_run``, would be),
        in list order. Empty when the list is already unique or the store has no
        labels list.
    """
    labels_path = Path(zarr_path) / "labels"
    if not labels_path.is_dir():
        return []
    group = zarr.open_group(
        str(labels_path),
        mode="r" if dry_run else "r+",
        use_consolidated=False,
    )
    attrs: dict[str, Any] = dict(group.attrs.asdict())
    ome: dict[str, Any] = attrs["ome"] if isinstance(attrs.get("ome"), dict) else {}
    # NGFF 0.5 (Zarr v3) nests the list under "ome"; NGFF 0.4 keeps it top-level.
    is_nested = isinstance(ome.get("labels"), list)
    names: list[str]
    if is_nested:
        names = ome["labels"]
    elif isinstance(attrs.get("labels"), list):
        names = attrs["labels"]
    else:
        return []

    seen: set[str] = set()
    removed: list[str] = []
    for name in names:
        if name in seen:
            removed.append(name)
        seen.add(name)
    if not removed or dry_run:
        return removed

    unique = list(dict.fromkeys(names))
    if is_nested:
        group.attrs["ome"] = {**ome, "labels": unique}
    else:
        group.attrs["labels"] = unique
    return removed


def _delete_element_from_disk_or_path(
    sdata_obj: Any,
    element_key: str,
    element_type: str,
) -> None:
    """Delete an element store, including orphaned stores missing from metadata."""
    delete_element = getattr(sdata_obj, "delete_element_from_disk", None)
    if callable(delete_element):
        try:
            delete_element(element_key)
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "delete_element_from_disk('%s') failed; trying path cleanup: %s",
                element_key,
                exc,
            )

    path = getattr(sdata_obj, "path", None)
    normalized = _ELEMENT_TYPE_ALIASES.get(str(element_type).lower())
    if path is None or normalized is None:
        raise RuntimeError(
            f"Cannot delete SpatialData element store for {element_key!r}; "
            "the object has no disk path."
        )
    element_path = Path(path) / normalized / element_key
    if not element_path.exists() and not element_path.is_symlink():
        raise FileNotFoundError(
            f"Cannot find on-disk SpatialData element store: {element_path}"
        )
    remove_path(element_path)


def delete_element(sdata_obj: Any, key: str, element_type: str) -> None:
    """Remove one element from disk and memory, keeping root metadata consistent.

    Args:
        sdata_obj: Disk-backed SpatialData object that holds the element.
        key: Element name.
        element_type: Element group, e.g. ``"images"`` or ``"tables"``.
    """
    element_key = str(key)
    _delete_element_from_disk_or_path(sdata_obj, element_key, element_type)
    container = _get_element_container(sdata_obj, element_type)
    if element_key in container:
        del container[element_key]
    # Consolidated root metadata still lists the deleted group until rewritten.
    _reconsolidate_metadata(sdata_obj, element_key, raise_errors=True)


def write_spatialdata_metadata(
    sdata_obj: Any,
    *,
    write_attrs: bool = True,
    write_transformations: bool = False,
) -> None:
    """Persist SpatialData metadata without rewriting element data when possible."""
    if write_transformations:
        write_transformations_fn = getattr(sdata_obj, "write_transformations", None)
        if callable(write_transformations_fn):
            write_transformations_fn()

    write_metadata = getattr(sdata_obj, "write_metadata", None)
    if callable(write_metadata):
        write_metadata(write_attrs=write_attrs)


def _get_element_container(sdata_obj: Any, element_type: str) -> Any:
    """Return the SpatialData element mapping for a singular or plural type name."""
    normalized = _ELEMENT_TYPE_ALIASES.get(str(element_type).lower())
    if normalized is None:
        valid = ", ".join(sorted(_ELEMENT_TYPE_ALIASES))
        raise ValueError(f"Unknown SpatialData element type {element_type!r}: {valid}")
    return getattr(sdata_obj, normalized)


def _can_retry_element_overwrite(exc: ValueError) -> bool:
    """Return True for SpatialData's same-store overwrite refusal."""
    text = str(exc)
    return ("Cannot overwrite" in text and "target path" in text) or (
        "Zarr store already exists" in text
        and "currently in use by the current SpatialData object" in text
    )


def normalize_points_for_latest_write(
    points_obj: Any,
    points_key: str = "points",
    *,
    points_canonical: bool = False,
    feature_categories: Sequence[str] | None = None,
) -> Any:
    """Normalize point-table dtypes so all Dask partitions share one pyarrow schema.

    Gene dictionaries can exceed int8 code range across partitions; this forces
    plain string types. Mixed integer/float/string identifiers are coerced to
    consistent types.

    With ``points_canonical`` the columns that are already in their canonical
    form are kept as they are, so no later step has to rebuild them with a
    pass over every partition:

    - A gene column that is categorical with known categories keeps its
      dtype and category order (the default casts it to strings, and the
      caller later recomputes and sorts the categories).
    - ``transcript_id`` and ``assignment`` keep an unsigned integer dtype,
      nullable or not. The default goes through ``float64``, which rounds IDs
      above 2**53, and narrows ``assignment`` to ``UInt32``; the fast path
      keeps the input width (e.g. ``uint64``). Nulls stay null either way.
    - ``cell`` keeps a non-nullable unsigned integer dtype. A nullable
      ``cell`` takes the default path, which writes a null as 0.

    A Dask Parquet round trip returns categoricals with *unknown* categories.
    Those are not canonical: with ``feature_categories`` the feature column
    (the ``feature_key`` of the points, else the first of ``gene``,
    ``feature_name`` and ``target``) is restored lazily, and each partition
    raises if a value is missing from the list. Any other gene column, and
    the feature column without the list, keeps known categories or falls
    back to the default string cast. Every other column is normalized as by
    default.

    Args:
        points_obj: A Dask or pandas DataFrame of transcript points.
        points_key: Name of the points element (for logging).
        points_canonical: Keep columns that are already canonical (see above).
            Off by default; the default output is unchanged.
        feature_categories: Known gene categories, in the order to keep, used
            only with ``points_canonical`` for the feature column when its
            categories are unknown or differ.

    Returns:
        The DataFrame with normalized column types.
    """
    if not hasattr(points_obj, "columns"):
        return points_obj

    df = points_obj
    cols = set(map(str, list(df.columns)))
    gene_cols = [col for col in ("gene", "feature_name", "target") if col in cols]
    point_attrs = dict(getattr(points_obj, "attrs", {}).get("spatialdata_attrs", {}))
    feature_key = point_attrs.get("feature_key")
    if feature_key not in gene_cols:
        feature_key = gene_cols[0] if gene_cols else None

    df = _preserve_observed_transcript_coordinates(df, cols)
    cols = set(map(str, list(df.columns)))

    # Gene columns: force to plain string to avoid categorical overflow
    for gene_col in gene_cols:
        if gene_col in cols:
            if points_canonical:
                canonical_genes = _canonical_feature_column(
                    df[gene_col],
                    feature_categories if gene_col == feature_key else None,
                )
                if canonical_genes is not None:
                    df[gene_col] = canonical_genes
                    continue
                log_status(
                    f"'{points_key}'.{gene_col} has no known categories; "
                    "casting it to strings"
                )
            try:
                df[gene_col] = df[gene_col].astype("string")
            except Exception:  # noqa: BLE001
                df[gene_col] = df[gene_col].astype(str)

    # Integer identifier columns: prefer unsigned ints, fall back to string.
    # ProSeg's assignment column is nullable; NULL means background/unassigned,
    # while 0 can be a valid zero-based ProSeg cell id.
    int_casts: dict[str, str] = {"cell": "uint32"}
    for c, target_dtype in int_casts.items():
        if c in cols:
            dtype = df[c].dtype
            if points_canonical and isinstance(dtype, np.dtype) and dtype.kind == "u":
                continue
            try:
                df[c] = df[c].astype("float64").fillna(0).astype(target_dtype)
            except Exception:  # noqa: BLE001
                try:
                    df[c] = df[c].fillna(0).astype(target_dtype)
                except Exception:  # noqa: BLE001
                    df[c] = df[c].astype("string")

    if TRANSCRIPT_ID_COLUMN in cols and not (
        points_canonical and is_unsigned_integer_dtype(df[TRANSCRIPT_ID_COLUMN].dtype)
    ):
        try:
            df[TRANSCRIPT_ID_COLUMN] = (
                df[TRANSCRIPT_ID_COLUMN].astype("float64").astype("UInt64")
            )
        except Exception:  # noqa: BLE001
            df[TRANSCRIPT_ID_COLUMN] = df[TRANSCRIPT_ID_COLUMN].astype("string")

    if "assignment" in cols and not (
        points_canonical and is_unsigned_integer_dtype(df["assignment"].dtype)
    ):
        try:
            df["assignment"] = df["assignment"].astype("float64").astype("UInt32")
        except Exception:  # noqa: BLE001
            try:
                numeric_assignment = pd.to_numeric(
                    df["assignment"],
                    errors="coerce",
                )
                df["assignment"] = numeric_assignment.astype("UInt32")
            except Exception:  # noqa: BLE001
                df["assignment"] = df["assignment"].astype("string")

    # cell_id as string for downstream assignment logic compatibility
    if "cell_id" in cols:
        try:
            df["cell_id"] = df["cell_id"].astype("string")
        except Exception:  # noqa: BLE001
            df["cell_id"] = df["cell_id"].astype(str)

    log_status(f"Normalized points schema for '{points_key}' (columns={len(cols)})")
    return df


def _preserve_observed_transcript_coordinates(df: Any, cols: set[str]) -> Any:
    """Make observed transcript coordinates canonical when ProSeg moved them.

    ProSeg writes inferred/repositioned transcript coordinates to ``x/y/z`` and
    the physical detected coordinates to ``observed_x/observed_y/observed_z``.
    MerXen's downstream code expects ``x/y`` to be physical transcript
    positions, so keep the ProSeg coordinates under explicit names.
    """
    for coord in ("x", "y", "z"):
        observed_col = f"observed_{coord}"
        moved_col = f"proseg_moved_{coord}"
        if coord not in cols or observed_col not in cols:
            continue
        if moved_col not in cols:
            df[moved_col] = df[coord]
            cols.add(moved_col)
        df[coord] = df[observed_col]
    return df


def _canonical_feature_column(
    values: Any,
    feature_categories: Sequence[str] | None,
) -> Any | None:
    """Return a gene column with known categories without a pass, if possible.

    Args:
        values: The Dask or pandas gene column.
        feature_categories: Categories to restore, in order, or None.

    Returns:
        ``values`` when it already has known categories (equal to
        ``feature_categories`` when given), a lazily recategorized column when
        ``feature_categories`` is given, or None when neither applies.
    """
    dtype = values.dtype
    is_known = isinstance(dtype, pd.CategoricalDtype) and (
        not isinstance(values, dd.Series) or bool(values.cat.known)
    )
    if feature_categories is None:
        return values if is_known else None
    target = pd.CategoricalDtype(categories=list(feature_categories))
    # Unordered dtypes compare equal whatever their category order; the order
    # is part of the canonical form, so compare the lists.
    if is_known and list(dtype.categories) == list(target.categories):
        return values
    if isinstance(values, dd.Series):
        return values.map_partitions(
            _recategorize_checked,
            target,
            meta=pd.Series(pd.Categorical([], dtype=target), name=values.name),
        )
    return _recategorize_checked(values, target)


def _recategorize_checked(values: pd.Series, dtype: pd.CategoricalDtype) -> pd.Series:
    """Cast one partition to ``dtype``, refusing values outside its categories."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        # ``astype`` keeps the old order when only the order differs.
        result = values.cat.set_categories(dtype.categories, ordered=dtype.ordered)
    else:
        result = values.astype(dtype)
    lost = result.isna() & values.notna()
    if bool(lost.any()):
        examples = values.loc[lost].astype(str).unique()[:5].tolist()
        raise ValueError(
            f"Gene values are missing from the known categories: {examples}"
        )
    return result


def _set_known_feature_categories(points_obj: Any, feature_key: str) -> Any:
    """Use a finite, known categorical gene vocabulary across Dask partitions."""
    if not isinstance(points_obj, dd.DataFrame):
        points_obj[feature_key] = points_obj[feature_key].astype("category")
        return points_obj
    feature_values = (
        points_obj[feature_key]
        .astype("string")
        .dropna()
        .drop_duplicates()
        .compute()
        .astype(str)
        .sort_values()
        .tolist()
    )
    dtype = pd.CategoricalDtype(categories=feature_values)
    points_obj[feature_key] = points_obj[feature_key].astype("string").astype(dtype)
    return points_obj


def _positive_label(value: Any) -> int | None:
    """Parse a positive mask label from a numeric or prefixed source ID."""
    if value is None or value is pd.NA:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = int(float(text))
    except ValueError:
        match = re.search(r"([0-9]+)$", text)
        if match is None:
            return None
        numeric = int(match.group(1))
    return numeric if numeric > 0 else None


def _stable_source_instance_mapping(values: Any) -> dict[str, int]:
    """Map opaque source IDs to deterministic positive operational IDs."""
    source = pd.Series(values, copy=False).astype(str)
    if bool(source.duplicated().any()):
        raise ValueError("Source segmentation contains duplicate cell identifiers")
    integer_mapping = _integer_source_instance_mapping(source)
    if integer_mapping is not None:
        return integer_mapping
    return {
        source_id: index + 1 for index, source_id in enumerate(sorted(source.tolist()))
    }


def _integer_source_instance_mapping(source: pd.Series) -> dict[str, int] | None:
    """Map source IDs to their own values when all are distinct positive integers.

    Args:
        source: Source cell IDs as strings.

    Returns:
        The mapping, or None when an ID is not a positive integer or two IDs
        parse to the same integer (the caller then numbers sorted IDs).
    """
    parsed: list[int] = []
    for value in source:
        try:
            number = int(value)
        except ValueError:
            return None
        if number <= 0 or number > np.iinfo(np.uint64).max:
            return None
        parsed.append(number)
    if len(set(parsed)) != len(parsed):
        return None
    return dict(zip(source.tolist(), parsed, strict=True))


def _canonicalize_source_points_partition(
    partition: pd.DataFrame,
    *,
    source_assignment_column: str | None,
    mapping: dict[str, int],
) -> pd.DataFrame:
    """Add canonical original-segmentation assignments to one points partition."""
    result = partition.copy()
    if source_assignment_column is None:
        return result
    source = result[source_assignment_column].astype("string")
    normalized = source.str.strip()
    unassigned = normalized.isna() | normalized.str.lower().isin(
        {"", "0", "-1", "nan", "none", "<na>", "unassigned"}
    )
    mapped = normalized.map(mapping)
    unknown = ~unassigned & mapped.isna()
    if bool(unknown.any()):
        examples = normalized.loc[unknown].head(5).tolist()
        raise ValueError(
            f"Transcript assignments reference unknown source cells: {examples}"
        )
    result[SOURCE_CELL_ID_COLUMN] = normalized.mask(unassigned, pd.NA)
    result["original_assignment"] = mapped.astype("UInt64")
    if source_assignment_column not in {
        SOURCE_CELL_ID_COLUMN,
        "original_assignment",
    }:
        result = result.drop(columns=[source_assignment_column])
    return result


def _require_canonical_points(points_obj: Any, points_key: str) -> None:
    """Check, from the Dask metadata only, that points are already canonical.

    Nothing is computed. The value-level preconditions (unique IDs,
    assignments that exist as shapes) are left to
    ``validate_merxen_schema_streaming``.

    Args:
        points_obj: The points element.
        points_key: Its name, for error messages.

    Raises:
        SpatialDataContractError: If the columns, dtypes or attrs are not the
            canonical ones ``prepare_source_spatialdata_contract`` would write.
    """
    prefix = f"points_canonical: {points_key!r}"
    if not isinstance(points_obj, dd.DataFrame):
        raise SpatialDataContractError(f"{prefix} is not a Dask DataFrame")
    try:
        PointsModel.validate(points_obj)
    except ValueError as error:
        raise SpatialDataContractError(
            f"{prefix} is not parsed points: {error}"
        ) from error
    point_attrs = dict(points_obj.attrs.get("spatialdata_attrs", {}))
    feature_key = point_attrs.get("feature_key")
    if feature_key not in points_obj.columns:
        raise SpatialDataContractError(f"{prefix} has no feature_key column")
    feature = points_obj[feature_key]
    if not isinstance(feature.dtype, pd.CategoricalDtype) or not feature.cat.known:
        raise SpatialDataContractError(
            f"{prefix}.{feature_key} must be categorical with known categories"
        )
    if TRANSCRIPT_ID_COLUMN not in points_obj.columns or points_obj[
        TRANSCRIPT_ID_COLUMN
    ].dtype != np.dtype(np.uint64):
        raise SpatialDataContractError(f"{prefix} needs a uint64 transcript_id")
    instance_key = point_attrs.get("instance_key")
    source_column = first_existing_col(points_obj, ["cell_id", "EntityID"])
    if source_column is not None:
        raise SpatialDataContractError(
            f"{prefix} has a source assignment column {source_column!r} that "
            "still needs mapping"
        )
    if "original_assignment" in points_obj.columns:
        if instance_key != "original_assignment":
            raise SpatialDataContractError(
                f"{prefix} must use 'original_assignment' as instance_key"
            )
        if points_obj["original_assignment"].dtype != pd.UInt64Dtype():
            raise SpatialDataContractError(
                f"{prefix}.original_assignment must be UInt64"
            )
    elif instance_key is not None:
        raise SpatialDataContractError(
            f"{prefix} has a source assignment column {instance_key!r} that "
            "still needs mapping"
        )


def prepare_source_spatialdata_contract(
    sdata_obj: Any,
    *,
    platform: str,
    points_canonical: bool = False,
) -> None:
    """Canonicalize an instrument-reader SpatialData object before first write.

    By default every points element is rewritten: source assignments are mapped
    to canonical instance IDs, ``transcript_id`` is renumbered (the source IDs
    move to ``source_transcript_id``), the gene categories are recomputed and
    sorted, and the points are re-parsed. That takes two full passes over the
    points (a row count per partition and the category scan) before the write.

    ``points_canonical=True`` is for readers that already emit canonical
    points. It skips all of the above for every points element and checks only
    the Dask metadata, so nothing is computed here. Shapes, tables, the schema
    stamp and the segmentation registry are handled as by default. The caller
    guarantees, for every points element:

    - it was built with ``PointsModel.parse(..., sort=True)`` and carries its
      transformations;
    - the feature column is categorical with *known* categories, in the order
      to keep (they are not re-sorted, unlike the default);
    - ``transcript_id`` is ``uint64``, positive and unique, and is kept as is
      (no ``source_transcript_id`` is added);
    - with a cell table, assignments are already canonical instance IDs in a
      nullable ``UInt64`` ``original_assignment`` column registered as the
      points ``instance_key``: the IDs the table maps its cells to. The table
      must give them explicitly, as an instance-label column distinct from
      the source cell ID (e.g. the cell label values) or as source cell IDs
      that are distinct positive integers. Source IDs that would be numbered
      by sorted rank are refused, because canonical points cannot be checked
      against that numbering without a pass;
    - no source assignment column (``cell_id``, ``EntityID``) is left;
      points without assignments carry no ``instance_key``;
    - partitions carry a default RangeIndex, as ``reset_index(drop=True)``
      leaves them.

    The metadata checks run before anything is changed and raise on a wrong
    column, dtype or attr. The value-level guarantees (IDs positive and
    unique, assignments present as shapes) are not checked here; the caller
    runs ``validate_merxen_schema_streaming``. Neither check can tell a
    permutation of correct assignments from the right ones; that needs a
    comparison with the vendor's cell-by-gene counts.

    Args:
        sdata_obj: SpatialData object straight from an instrument reader.
        platform: Platform name recorded in the schema stamp.
        points_canonical: Trust the canonical points described above.

    Raises:
        SpatialDataContractError: With ``points_canonical``, if a points element
            is not canonical according to its metadata, or the table would
            number its cells by sorted rank.
    """
    if points_canonical:
        for points_key, points_obj in getattr(sdata_obj, "points", {}).items():
            _require_canonical_points(points_obj, str(points_key))
    primary_points = choose_primary_points_key(sdata_obj)
    stamp_merxen_schema(
        sdata_obj,
        primary_points_key=primary_points,
        platform=platform,
    )

    tables = getattr(sdata_obj, "tables", {})
    points = getattr(sdata_obj, "points", {})
    table_key = "table" if "table" in tables else None
    table_obj = tables.get(table_key) if table_key is not None else None
    if table_obj is None:
        if points_canonical:
            return
        for points_key in list(points):
            points[points_key] = with_stable_transcript_ids(
                points[points_key],
                preserve_existing=True,
            )
        return

    attrs = dict(table_obj.uns.get("spatialdata_attrs", {}))
    old_instance_key = attrs.get("instance_key")
    if old_instance_key not in table_obj.obs.columns:
        old_instance_key = first_existing_col(
            table_obj.obs,
            ["cell_id", "cell", "EntityID"],
        )
    source_id_col = first_existing_col(
        table_obj.obs,
        [SOURCE_CELL_ID_COLUMN, "cell_id", "EntityID"],
    )
    if source_id_col is None:
        source_id_col = old_instance_key
    source_ids = (
        table_obj.obs[source_id_col].astype(str)
        if source_id_col is not None
        else pd.Series(table_obj.obs_names.astype(str), index=table_obj.obs.index)
    )
    if bool(source_ids.duplicated().any()):
        raise ValueError("Source segmentation contains duplicate cell identifiers")

    # Some readers expose both the instrument's opaque cell ID and a positive
    # label value used by a raster segmentation. Xenium is one example:
    # transcripts use ``cell_id``, while the table is linked to
    # ``cell_labels``. Preserve those existing label values so the canonical
    # instance IDs remain aligned with the raster, but key the transcript
    # lookup by the opaque source IDs.
    if old_instance_key is not None and old_instance_key != source_id_col:
        instance_ids = canonical_instance_series(
            table_obj.obs[old_instance_key],
            field_name=str(old_instance_key),
        )
        if bool(instance_ids.duplicated().any()):
            raise ValueError("Source segmentation contains duplicate instance labels")
        mapping = dict(
            zip(
                source_ids.tolist(),
                instance_ids.astype(np.uint64).tolist(),
                strict=True,
            )
        )
    else:
        if (
            points_canonical
            and any(
                "original_assignment" in points_obj.columns
                for points_obj in points.values()
            )
            and _integer_source_instance_mapping(source_ids) is None
        ):
            raise SpatialDataContractError(
                "points_canonical: the cell table has no instance-label column "
                "and its source cell IDs are not distinct positive integers, so "
                "its cells would be numbered by sorted rank"
            )
        mapping = _stable_source_instance_mapping(source_ids)
        instance_ids = source_ids.map(mapping).astype("uint64")

    region_key = str(attrs.get("region_key", "region"))
    regions = attrs.get("region")
    if isinstance(regions, str):
        region_names = [regions]
    elif regions is None:
        region_names = table_obj.obs[region_key].astype(str).unique().tolist()
    else:
        region_names = [str(value) for value in regions]

    # The Xenium reader associates its table with ``cell_labels`` when raster
    # labels are requested, even when polygonal ``cell_boundaries`` are also
    # available. MerXen segmentation branches are shape-backed, so select the
    # corresponding cell shape and preserve the reader's label values as the
    # canonical IDs shared by points, shapes, and the table.
    if not any(region_name in sdata_obj.shapes for region_name in region_names):
        preferred_shape_keys = [
            "cell_boundaries",
            "cell_circles",
            *[
                str(key)
                for key in sdata_obj.shapes
                if "cell" in str(key).lower() and "nucleus" not in str(key).lower()
            ],
        ]
        shape_region = next(
            (key for key in preferred_shape_keys if key in sdata_obj.shapes),
            None,
        )
        if shape_region is not None:
            region_names = [shape_region]

    for region_name in region_names:
        if region_name not in sdata_obj.shapes:
            continue
        shape = sdata_obj.shapes[region_name]
        shape_source_col = first_existing_col(
            shape,
            [
                SOURCE_CELL_ID_COLUMN,
                str(source_id_col) if source_id_col is not None else "",
                str(old_instance_key) if old_instance_key is not None else "",
                "cell_id",
                "EntityID",
            ],
        )
        shape_source = (
            shape[shape_source_col].astype(str)
            if shape_source_col is not None
            else pd.Series(shape.index.astype(str), index=shape.index)
        )
        shape_ids = shape_source.map(mapping)
        if bool(shape_ids.isna().any()):
            raise ValueError(
                f"Shape {region_name!r} contains IDs absent from its cell table"
            )
        gdf = shape.copy()
        gdf[SOURCE_CELL_ID_COLUMN] = shape_source.to_numpy(dtype=object)
        gdf[INSTANCE_ID_COLUMN] = shape_ids.to_numpy(dtype=np.uint64)
        if shape_source_col not in {
            None,
            SOURCE_CELL_ID_COLUMN,
            INSTANCE_ID_COLUMN,
        }:
            gdf = gdf.drop(columns=[shape_source_col])
        gdf.index = pd.Index(
            gdf[INSTANCE_ID_COLUMN],
            dtype="uint64",
            name=INSTANCE_ID_COLUMN,
        )
        transformations = get_transformation(shape, get_all=True)
        gdf.attrs.pop("transform", None)
        sdata_obj.shapes[region_name] = ShapesModel.parse(
            gdf,
            transformations=transformations,
        )

    table = table_obj.copy()
    if len(region_names) == 1:
        table.obs[region_key] = pd.Categorical(np.repeat(region_names[0], table.n_obs))
    table.obs[SOURCE_CELL_ID_COLUMN] = source_ids.to_numpy(dtype=object)
    table.obs[INSTANCE_ID_COLUMN] = instance_ids.to_numpy(dtype=np.uint64)
    for legacy_id_col in {old_instance_key, source_id_col}:
        if legacy_id_col not in {
            None,
            SOURCE_CELL_ID_COLUMN,
            INSTANCE_ID_COLUMN,
        }:
            del table.obs[legacy_id_col]
    table.obs_names = table.obs[INSTANCE_ID_COLUMN].astype(str).to_numpy()
    table.uns.pop("spatialdata_attrs", None)
    sdata_obj.tables[table_key] = TableModel.parse(
        table,
        region=region_names[0] if len(region_names) == 1 else region_names,
        region_key=region_key,
        instance_key=INSTANCE_ID_COLUMN,
    )

    for points_key in list(sdata_obj.points):
        if points_canonical:
            continue
        points_obj = sdata_obj.points[points_key]
        transformations = get_transformation(points_obj, get_all=True)
        point_attrs = dict(points_obj.attrs.get("spatialdata_attrs", {}))
        source_assignment_col = point_attrs.get("instance_key")
        if source_assignment_col not in points_obj.columns:
            source_assignment_col = first_existing_col(
                points_obj,
                ["cell_id", "EntityID"],
            )
        if isinstance(points_obj, dd.DataFrame):
            meta = _canonicalize_source_points_partition(
                points_obj._meta,
                source_assignment_column=source_assignment_col,
                mapping=mapping,
            )
            points_obj = points_obj.map_partitions(
                _canonicalize_source_points_partition,
                source_assignment_column=source_assignment_col,
                mapping=mapping,
                meta=meta,
            )
        else:
            points_obj = _canonicalize_source_points_partition(
                points_obj,
                source_assignment_column=source_assignment_col,
                mapping=mapping,
            )
        points_obj = with_stable_transcript_ids(
            points_obj,
            preserve_existing=True,
        ).reset_index(drop=True)
        x_col = first_existing_col(
            points_obj,
            ["x", "global_x", "x_location"],
        )
        y_col = first_existing_col(
            points_obj,
            ["y", "global_y", "y_location"],
        )
        z_col = first_existing_col(
            points_obj,
            ["z", "global_z", "z_location"],
        )
        gene_col = first_existing_col(
            points_obj,
            ["gene", "feature_name", "target"],
        )
        if x_col is None or y_col is None or gene_col is None:
            raise KeyError("Could not resolve source transcript coordinates and gene")
        if isinstance(points_obj, dd.DataFrame):
            points_obj = _set_known_feature_categories(points_obj, gene_col)
        coordinates = {"x": x_col, "y": y_col}
        if z_col is not None:
            coordinates["z"] = z_col
        parse_kwargs: dict[str, Any] = {
            "coordinates": coordinates,
            "feature_key": gene_col,
            "transformations": transformations,
            "sort": True,
        }
        if "original_assignment" in points_obj.columns:
            parse_kwargs["instance_key"] = "original_assignment"
        sdata_obj.points[points_key] = PointsModel.parse(points_obj, **parse_kwargs)

    if primary_points is not None and region_names:
        register_segmentation_branch(
            sdata_obj,
            "original",
            points_key=primary_points,
            assignment_column=(
                "original_assignment"
                if "original_assignment" in sdata_obj.points[primary_points].columns
                else None
            ),
            shape_key=region_names[0],
            table_key=table_key,
            id_namespace=ORIGINAL_ID_NAMESPACE,
            legacy_aliases=("original_seg",),
        )
        validate_merxen_schema(sdata_obj, deep=False)


def _proseg_identifier_mapping(
    sdata_obj: Any,
) -> tuple[dict[int, int], dict[int, str], str]:
    """Build a deterministic ProSeg-internal to canonical instance mapping."""
    candidate_tables = [
        key for key in ("table", "table_MOSAIK_proseg") if key in sdata_obj.tables
    ]
    table_key = next(
        (
            key
            for key in candidate_tables
            if (
                "original_cell_id" in sdata_obj.tables[key].obs.columns
                or SOURCE_CELL_ID_COLUMN in sdata_obj.tables[key].obs.columns
            )
        ),
        candidate_tables[0] if candidate_tables else None,
    )
    if table_key is None:
        raise KeyError("Could not find the ProSeg cell table used for ID mapping")

    obs = sdata_obj.tables[table_key].obs
    internal_col = first_existing_col(
        obs,
        [PROSEG_INTERNAL_ID_COLUMN, "cell", "cell_id"],
    )
    if internal_col is None:
        internal = pd.Series(
            np.arange(len(obs), dtype=np.uint64),
            index=obs.index,
        )
    else:
        internal = pd.to_numeric(obs[internal_col], errors="raise").astype("uint64")
    source_col = first_existing_col(
        obs,
        [SOURCE_CELL_ID_COLUMN, "original_cell_id"],
    )
    source = (
        obs[source_col].astype(str)
        if source_col is not None
        else pd.Series(internal.astype(str), index=obs.index)
    )

    provisional = [_positive_label(value) for value in source]
    valid_values = [value for value in provisional if value is not None]
    next_allocated = max(valid_values, default=0) + 1
    used: set[int] = set()
    mapping: dict[int, int] = {}
    source_ids: dict[int, str] = {}
    rows = sorted(
        zip(internal.tolist(), source.tolist(), provisional, strict=True),
        key=lambda item: int(item[0]),
    )
    for internal_id, source_id, candidate in rows:
        canonical = candidate
        if canonical is None or canonical in used:
            while next_allocated in used:
                next_allocated += 1
            canonical = next_allocated
            next_allocated += 1
        used.add(int(canonical))
        mapping[int(internal_id)] = int(canonical)
        source_ids[int(internal_id)] = str(source_id)
    return mapping, source_ids, table_key


def _map_nullable_ids(values: pd.Series, mapping: dict[int, int]) -> pd.Series:
    """Map nullable zero-based internal IDs to positive canonical IDs."""
    numeric = pd.to_numeric(values, errors="coerce")
    mapped = numeric.map(mapping)
    missing = numeric.notna() & mapped.isna()
    if bool(missing.any()):
        examples = numeric.loc[missing].head(5).tolist()
        raise ValueError(f"Assignments reference unknown ProSeg cells: {examples}")
    return mapped.astype("UInt64")


def _canonicalize_proseg_points_partition(
    partition: pd.DataFrame,
    *,
    mapping: dict[int, int],
    quality_column_alias: str | None,
) -> pd.DataFrame:
    """Canonicalize assignment fields in one transcript partition."""
    result = partition.copy()
    if PROSEG_ASSIGNMENT_COLUMN in result.columns:
        if PROSEG_INTERNAL_ID_COLUMN in result.columns:
            internal = pd.to_numeric(
                result[PROSEG_INTERNAL_ID_COLUMN],
                errors="coerce",
            ).astype("UInt64")
        else:
            internal = pd.to_numeric(
                result[PROSEG_ASSIGNMENT_COLUMN],
                errors="coerce",
            ).astype("UInt64")
        result[PROSEG_INTERNAL_ID_COLUMN] = internal
        result[PROSEG_ASSIGNMENT_COLUMN] = _map_nullable_ids(internal, mapping)

    if LEGACY_PROSEG_MASK_ASSIGNMENT_COLUMN in result.columns:
        result[PROSEG_GEOMETRY_ASSIGNMENT_COLUMN] = _map_nullable_ids(
            result[LEGACY_PROSEG_MASK_ASSIGNMENT_COLUMN],
            mapping,
        )
        result = result.drop(columns=[LEGACY_PROSEG_MASK_ASSIGNMENT_COLUMN])
    elif PROSEG_GEOMETRY_ASSIGNMENT_COLUMN in result.columns:
        result[PROSEG_GEOMETRY_ASSIGNMENT_COLUMN] = canonical_instance_series(
            result[PROSEG_GEOMETRY_ASSIGNMENT_COLUMN],
            field_name=PROSEG_GEOMETRY_ASSIGNMENT_COLUMN,
            allow_null=True,
        )

    if "hybrid_assignment" in result.columns:
        result["hybrid_assignment"] = canonical_instance_series(
            result["hybrid_assignment"],
            field_name="hybrid_assignment",
            allow_null=True,
        )
    if quality_column_alias is not None and "qv" in result.columns:
        result[quality_column_alias] = pd.to_numeric(
            result["qv"],
            errors="coerce",
        ).astype("float32")
    if "hybrid_assignment_source" in result.columns:
        result["hybrid_assignment_source"] = result["hybrid_assignment_source"].astype(
            "category"
        )
    return result


def _canonicalize_proseg_points(
    points_obj: Any,
    *,
    mapping: dict[int, int],
    quality_column_alias: str | None,
    points_canonical: bool = False,
    feature_categories: Sequence[str] | None = None,
) -> Any:
    """Canonicalize and reparse one ProSeg transcript points element.

    Args:
        points_obj: The ProSeg points element.
        mapping: ProSeg-internal to canonical instance IDs.
        quality_column_alias: Optional name under which to keep ``qv``.
        points_canonical: Skip the full passes for columns that are already
            canonical: keep a ``uint64`` ``transcript_id`` (the caller
            guarantees it is positive and unique, e.g. carried through from
            canonical source points) instead of counting every partition to
            renumber it, and keep known gene categories (restored lazily from
            ``feature_categories`` after a Parquet round trip) instead of
            recomputing and sorting them. Assignment mapping is unchanged; it
            is lazy.
        feature_categories: Known gene categories, see
            ``normalize_points_for_latest_write``.

    Returns:
        The parsed, canonical points element.
    """
    transformations = get_transformation(points_obj, get_all=True)
    points_obj = normalize_points_for_latest_write(
        points_obj,
        points_canonical=points_canonical,
        feature_categories=feature_categories,
    )
    if isinstance(points_obj, dd.DataFrame):
        meta = _canonicalize_proseg_points_partition(
            points_obj._meta,
            mapping=mapping,
            quality_column_alias=quality_column_alias,
        )
        points_obj = points_obj.map_partitions(
            _canonicalize_proseg_points_partition,
            mapping=mapping,
            quality_column_alias=quality_column_alias,
            meta=meta,
        )
    else:
        points_obj = _canonicalize_proseg_points_partition(
            points_obj,
            mapping=mapping,
            quality_column_alias=quality_column_alias,
        )
    keep_transcript_ids = (
        points_canonical
        and TRANSCRIPT_ID_COLUMN in points_obj.columns
        and points_obj[TRANSCRIPT_ID_COLUMN].dtype == np.dtype(np.uint64)
    )
    if not keep_transcript_ids:
        points_obj = with_stable_transcript_ids(points_obj)
    points_obj = points_obj.reset_index(drop=True)

    x_col = first_existing_col(
        points_obj,
        ["x", "observed_x", "x_micron", "global_x"],
    )
    y_col = first_existing_col(
        points_obj,
        ["y", "observed_y", "y_micron", "global_y"],
    )
    z_col = first_existing_col(
        points_obj,
        ["z", "observed_z", "z_micron", "global_z"],
    )
    gene_col = first_existing_col(points_obj, ["gene", "feature_name", "target"])
    if x_col is None or y_col is None or gene_col is None:
        raise KeyError(
            "Could not resolve coordinates and gene column for ProSeg points"
        )
    has_known_genes = points_canonical and (
        _canonical_feature_column(points_obj[gene_col], None) is not None
    )
    if isinstance(points_obj, dd.DataFrame) and not has_known_genes:
        points_obj = _set_known_feature_categories(points_obj, gene_col)

    coordinates = {"x": x_col, "y": y_col}
    if z_col is not None:
        coordinates["z"] = z_col
    parse_kwargs: dict[str, Any] = {
        "coordinates": coordinates,
        "feature_key": gene_col,
        "transformations": transformations,
        "sort": True,
    }
    if PROSEG_ASSIGNMENT_COLUMN in points_obj.columns:
        parse_kwargs["instance_key"] = PROSEG_ASSIGNMENT_COLUMN
    return PointsModel.parse(points_obj, **parse_kwargs)


def _canonicalize_proseg_shape(
    shape_obj: Any,
    *,
    mapping: dict[int, int],
    source_ids: dict[int, str],
) -> Any:
    """Canonicalize a ProSeg-derived shape while preserving internal IDs."""
    gdf = shape_obj.copy()
    internal_col = first_existing_col(
        gdf,
        [PROSEG_INTERNAL_ID_COLUMN, "cell", "cell_id"],
    )
    internal = (
        pd.to_numeric(gdf[internal_col], errors="raise").astype("uint64")
        if internal_col is not None
        else pd.Series(gdf.index, index=gdf.index).astype("uint64")
    )
    canonical = internal.map(mapping)
    if bool(canonical.isna().any()):
        raise ValueError("ProSeg shape contains cells absent from the ProSeg table")
    gdf[PROSEG_INTERNAL_ID_COLUMN] = internal.to_numpy(dtype=np.uint64)
    gdf[SOURCE_CELL_ID_COLUMN] = [source_ids[int(value)] for value in internal.tolist()]
    gdf[INSTANCE_ID_COLUMN] = canonical.to_numpy(dtype=np.uint64)
    gdf = gdf.drop(
        columns=[column for column in ("cell", "cell_id") if column in gdf.columns]
    )
    gdf.index = pd.Index(
        gdf[INSTANCE_ID_COLUMN].to_numpy(dtype=np.uint64),
        dtype="uint64",
        name=INSTANCE_ID_COLUMN,
    )
    transformations = get_transformation(shape_obj, get_all=True)
    gdf.attrs.pop("transform", None)
    return ShapesModel.parse(gdf, transformations=transformations)


def _direct_shape_instance_ids(shape_obj: Any) -> Any:
    """Canonicalize Cellpose/hybrid shapes whose IDs already encode mask labels."""
    gdf = shape_obj.copy()
    source_col = first_existing_col(
        gdf,
        [SOURCE_CELL_ID_COLUMN, INSTANCE_ID_COLUMN, "cell_id", "cellpose_label"],
    )
    source = (
        gdf[source_col].astype(str)
        if source_col is not None
        else pd.Series(gdf.index.astype(str), index=gdf.index)
    )
    parsed = [_positive_label(value) for value in source]
    if any(value is None for value in parsed):
        raise ValueError("Could not parse positive mask labels from shape identifiers")
    canonical = np.asarray(parsed, dtype=np.uint64)
    if len(np.unique(canonical)) != len(canonical):
        raise ValueError("Shape identifiers are not unique")
    gdf[SOURCE_CELL_ID_COLUMN] = source.to_numpy(dtype=object)
    gdf[INSTANCE_ID_COLUMN] = canonical
    gdf = gdf.drop(
        columns=[column for column in ("cell", "cell_id") if column in gdf.columns]
    )
    gdf.index = pd.Index(
        canonical,
        dtype="uint64",
        name=INSTANCE_ID_COLUMN,
    )
    transformations = get_transformation(shape_obj, get_all=True)
    gdf.attrs.pop("transform", None)
    return ShapesModel.parse(gdf, transformations=transformations)


def _canonicalize_table(
    table_obj: Any,
    *,
    mode: str,
    mapping: dict[int, int],
    source_ids: dict[int, str],
) -> Any:
    """Canonicalize the instance key for one derived cell table."""
    table = table_obj.copy()
    attrs = dict(table.uns.get("spatialdata_attrs", {}))
    old_instance_key = attrs.get("instance_key")
    if mode == "proseg":
        internal_col = first_existing_col(
            table.obs,
            [PROSEG_INTERNAL_ID_COLUMN, "cell", "cell_id"],
        )
        internal = (
            pd.to_numeric(table.obs[internal_col], errors="raise").astype("uint64")
            if internal_col is not None
            else pd.Series(
                np.arange(len(table.obs), dtype=np.uint64),
                index=table.obs.index,
            )
        )
        canonical = internal.map(mapping)
        if bool(canonical.isna().any()):
            raise ValueError("ProSeg table contains cells absent from the ID mapping")
        table.obs[PROSEG_INTERNAL_ID_COLUMN] = internal.to_numpy(dtype=np.uint64)
        table.obs[SOURCE_CELL_ID_COLUMN] = [
            source_ids[int(value)] for value in internal.tolist()
        ]
        table.obs[INSTANCE_ID_COLUMN] = canonical.to_numpy(dtype=np.uint64)
    else:
        source_candidates = [SOURCE_CELL_ID_COLUMN, INSTANCE_ID_COLUMN]
        if isinstance(old_instance_key, str):
            source_candidates.append(old_instance_key)
        source_candidates.append("cell_id")
        source_col = first_existing_col(
            table.obs,
            source_candidates,
        )
        source = (
            table.obs[source_col].astype(str)
            if source_col is not None
            else pd.Series(table.obs_names.astype(str), index=table.obs.index)
        )
        parsed = [_positive_label(value) for value in source]
        if any(value is None for value in parsed):
            raise ValueError("Could not parse positive table instance identifiers")
        table.obs[SOURCE_CELL_ID_COLUMN] = source.to_numpy(dtype=object)
        table.obs[INSTANCE_ID_COLUMN] = np.asarray(parsed, dtype=np.uint64)

    for column in ("cell", "cell_id"):
        if column in table.obs.columns and column != INSTANCE_ID_COLUMN:
            del table.obs[column]
    table.obs_names = table.obs[INSTANCE_ID_COLUMN].astype(str).to_numpy()
    region_key = str(attrs.get("region_key", "region"))
    region = attrs.get("region")
    if region is None:
        if region_key not in table.obs.columns:
            raise ValueError("Table has no SpatialData region metadata")
        values = table.obs[region_key].astype(str).unique().tolist()
        region = values[0] if len(values) == 1 else values
    table.uns.pop("spatialdata_attrs", None)
    return TableModel.parse(
        table,
        region=region,
        region_key=region_key,
        instance_key=INSTANCE_ID_COLUMN,
    )


def _canonicalize_original_region(
    sdata_obj: Any,
) -> tuple[str, str] | None:
    """Canonicalize the platform-original table and its annotated shape."""
    table_key = "table_original"
    if table_key not in sdata_obj.tables:
        return None
    table_obj = sdata_obj.tables[table_key]
    attrs = dict(table_obj.uns.get("spatialdata_attrs", {}))
    region = attrs.get("region")
    if isinstance(region, str):
        shape_key = region
    elif region is not None and len(region) == 1:
        shape_key = str(region[0])
    else:
        return None
    if shape_key not in sdata_obj.shapes:
        return None

    old_instance_key = attrs.get("instance_key")
    if old_instance_key not in table_obj.obs.columns:
        old_instance_key = first_existing_col(
            table_obj.obs,
            [SOURCE_CELL_ID_COLUMN, "cell_id", "cell", "EntityID"],
        )
    source_id_col = first_existing_col(
        table_obj.obs,
        [SOURCE_CELL_ID_COLUMN, "cell_id", "EntityID"],
    )
    if source_id_col is None:
        source_id_col = old_instance_key
    table_source = (
        table_obj.obs[source_id_col].astype(str)
        if source_id_col is not None
        else pd.Series(table_obj.obs_names.astype(str), index=table_obj.obs.index)
    )
    if bool(table_source.duplicated().any()):
        raise ValueError("table_original contains duplicate source cell identifiers")
    if old_instance_key is not None and old_instance_key != source_id_col:
        table_ids = canonical_instance_series(
            table_obj.obs[old_instance_key],
            field_name=str(old_instance_key),
        )
        if bool(table_ids.duplicated().any()):
            raise ValueError("table_original contains duplicate instance labels")
        mapping = dict(
            zip(
                table_source.tolist(),
                table_ids.astype(np.uint64).tolist(),
                strict=True,
            )
        )
    else:
        mapping = _stable_source_instance_mapping(table_source)
        table_ids = table_source.map(mapping).astype("uint64")

    shape_obj = sdata_obj.shapes[shape_key]
    shape_source_col = first_existing_col(
        shape_obj,
        [
            SOURCE_CELL_ID_COLUMN,
            str(source_id_col) if source_id_col is not None else "",
            str(old_instance_key) if old_instance_key is not None else "",
            "cell_id",
            "cell",
            "EntityID",
        ],
    )
    shape_source = (
        shape_obj[shape_source_col].astype(str)
        if shape_source_col is not None
        else pd.Series(shape_obj.index.astype(str), index=shape_obj.index)
    )
    shape_ids = shape_source.map(mapping)
    if bool(shape_ids.isna().any()):
        raise ValueError("Original shape IDs do not match table_original")
    gdf = shape_obj.copy()
    gdf[SOURCE_CELL_ID_COLUMN] = shape_source.to_numpy(dtype=object)
    gdf[INSTANCE_ID_COLUMN] = shape_ids.to_numpy(dtype=np.uint64)
    if shape_source_col not in {
        None,
        SOURCE_CELL_ID_COLUMN,
        INSTANCE_ID_COLUMN,
    }:
        gdf = gdf.drop(columns=[shape_source_col])
    gdf.index = pd.Index(
        gdf[INSTANCE_ID_COLUMN],
        dtype="uint64",
        name=INSTANCE_ID_COLUMN,
    )
    transformations = get_transformation(shape_obj, get_all=True)
    gdf.attrs.pop("transform", None)
    sdata_obj.shapes[shape_key] = ShapesModel.parse(
        gdf,
        transformations=transformations,
    )

    table = table_obj.copy()
    table.obs[SOURCE_CELL_ID_COLUMN] = table_source.to_numpy(dtype=object)
    table.obs[INSTANCE_ID_COLUMN] = table_ids.to_numpy(dtype=np.uint64)
    for legacy_id_col in {old_instance_key, source_id_col}:
        if legacy_id_col not in {
            None,
            SOURCE_CELL_ID_COLUMN,
            INSTANCE_ID_COLUMN,
        }:
            del table.obs[legacy_id_col]
    table.obs_names = table.obs[INSTANCE_ID_COLUMN].astype(str).to_numpy()
    region_key = str(attrs.get("region_key", "region"))
    table.uns.pop("spatialdata_attrs", None)
    sdata_obj.tables[table_key] = TableModel.parse(
        table,
        region=shape_key,
        region_key=region_key,
        instance_key=INSTANCE_ID_COLUMN,
    )
    return shape_key, table_key


def upgrade_spatialdata_contract_in_memory(
    sdata_obj: Any,
    *,
    quality_column_alias: str | None = None,
    platform: str | None = None,
    points_canonical: bool = False,
    feature_categories: Sequence[str] | None = None,
) -> bool:
    """Upgrade an in-memory ProSeg SpatialData object to the current contract.

    Args:
        sdata_obj: SpatialData object read from a ProSeg output.
        quality_column_alias: Optional name under which to keep ProSeg's ``qv``.
        platform: Optional platform recorded in the schema stamp.
        points_canonical: Opt-in fast path for points whose transcript IDs and
            gene categories are already canonical; see
            ``_canonicalize_proseg_points``. Off by default.
        feature_categories: Known gene categories for every points element,
            used with ``points_canonical`` after a Parquet round trip.

    Returns:
        True when the object was upgraded, False when it was already current.
    """
    current = dict(getattr(sdata_obj, "attrs", {}).get(MERXEN_SCHEMA_ATTR, {}))
    if current.get("schema_version") == MERXEN_SCHEMA_VERSION:
        return False

    mapping, source_ids, base_table_key = _proseg_identifier_mapping(sdata_obj)
    primary_points = choose_primary_points_key(sdata_obj)
    for points_key in list(sdata_obj.points):
        sdata_obj.points[points_key] = _canonicalize_proseg_points(
            sdata_obj.points[points_key],
            mapping=mapping,
            quality_column_alias=quality_column_alias,
            points_canonical=points_canonical,
            feature_categories=feature_categories,
        )

    proseg_shape_keys = [
        str(key)
        for key in list(sdata_obj.shapes)
        if (
            str(key) in {"cell_boundaries", "cell_boundaries_refined"}
            or ("proseg" in str(key).lower() and "hybrid" not in str(key).lower())
        )
    ]
    for shape_key in proseg_shape_keys:
        sdata_obj.shapes[shape_key] = _canonicalize_proseg_shape(
            sdata_obj.shapes[shape_key],
            mapping=mapping,
            source_ids=source_ids,
        )
    for shape_key in list(sdata_obj.shapes):
        lower = str(shape_key).lower()
        if "hybrid" in lower or "cellpose" in lower:
            sdata_obj.shapes[shape_key] = _direct_shape_instance_ids(
                sdata_obj.shapes[shape_key]
            )

    renamed_tables: dict[str, Any] = {}
    for table_key in list(sdata_obj.tables):
        lower = str(table_key).lower()
        if (
            table_key == base_table_key
            or (
                "proseg" in lower
                and "hybrid" not in lower
                and "mask_assignment" not in lower
                and "geometry_assignment" not in lower
            )
            or "proseg_mask_assignment" in lower
            or "proseg_geometry_assignment" in lower
        ):
            mode = "proseg"
        elif "hybrid" in lower or "cellpose" in lower:
            mode = "direct"
        else:
            continue
        normalized_key = str(table_key).replace(
            "proseg_mask_assignment",
            "proseg_geometry_assignment",
        )
        renamed_tables[normalized_key] = _canonicalize_table(
            sdata_obj.tables[table_key],
            mode=mode,
            mapping=mapping,
            source_ids=source_ids,
        )
        if normalized_key != table_key:
            del sdata_obj.tables[table_key]
    for table_key, table in renamed_tables.items():
        sdata_obj.tables[table_key] = table

    original_region = _canonicalize_original_region(sdata_obj)
    stamp_merxen_schema(
        sdata_obj,
        primary_points_key=primary_points,
        platform=platform,
    )
    proseg_shape = (
        "MOSAIK_proseg" if "MOSAIK_proseg" in sdata_obj.shapes else proseg_shape_keys[0]
    )
    proseg_table = (
        "table_MOSAIK_proseg"
        if "table_MOSAIK_proseg" in sdata_obj.tables
        else base_table_key
    )
    if primary_points is not None:
        register_segmentation_branch(
            sdata_obj,
            "proseg",
            points_key=primary_points,
            assignment_column=PROSEG_ASSIGNMENT_COLUMN,
            background_column="background",
            shape_key=proseg_shape,
            table_key=proseg_table,
            id_namespace=PROSEG_ID_NAMESPACE,
            legacy_aliases=("reseg",),
        )
        geometry_table = "table_MOSAIK_proseg_geometry_assignment"
        if (
            PROSEG_GEOMETRY_ASSIGNMENT_COLUMN
            in sdata_obj.points[primary_points].columns
        ):
            register_segmentation_branch(
                sdata_obj,
                "proseg_geometry_assignment",
                points_key=primary_points,
                assignment_column=PROSEG_GEOMETRY_ASSIGNMENT_COLUMN,
                shape_key=proseg_shape,
                table_key=(
                    geometry_table if geometry_table in sdata_obj.tables else None
                ),
                id_namespace=PROSEG_ID_NAMESPACE,
            )
        if (
            "MOSAIK_cellpose" in sdata_obj.shapes
            and "table_MOSAIK_cellpose" in sdata_obj.tables
        ):
            register_segmentation_branch(
                sdata_obj,
                "cellpose",
                points_key=primary_points,
                assignment_column=None,
                shape_key="MOSAIK_cellpose",
                table_key="table_MOSAIK_cellpose",
                id_namespace=PROSEG_ID_NAMESPACE,
                legacy_aliases=("proseg_mask", "cellpose_mask"),
            )
        if (
            "MOSAIK_proseg_hybrid" in sdata_obj.shapes
            and "table_MOSAIK_proseg_hybrid" in sdata_obj.tables
            and "hybrid_assignment" in sdata_obj.points[primary_points].columns
        ):
            register_segmentation_branch(
                sdata_obj,
                "proseg_hybrid",
                points_key=primary_points,
                assignment_column="hybrid_assignment",
                background_column="hybrid_background",
                assignment_source_column="hybrid_assignment_source",
                shape_key="MOSAIK_proseg_hybrid",
                table_key="table_MOSAIK_proseg_hybrid",
                id_namespace=PROSEG_ID_NAMESPACE,
            )
        if original_region is not None:
            original_shape, original_table = original_region
            register_segmentation_branch(
                sdata_obj,
                "original",
                points_key=primary_points,
                assignment_column=None,
                shape_key=original_shape,
                table_key=original_table,
                id_namespace=ORIGINAL_ID_NAMESPACE,
                legacy_aliases=("original_seg",),
            )
    validate_merxen_schema(sdata_obj, deep=False)
    return True


def convert_to_latest_zarr(
    raw_path: Path,
    latest_path: Path,
    *,
    quality_column_alias: str | None = None,
    platform: str | None = None,
) -> Path:
    """Migrate a raw ProSeg zarr output to SpatialData V2 format.

    Reads the raw zarr, normalizes point-table schemas to avoid pyarrow
    partition mismatches, and writes a clean V2 zarr.

    Args:
        raw_path: Path to the raw zarr (from ProSeg output).
        latest_path: Destination path for the converted zarr.
        quality_column_alias: Optional platform-native name under which to retain
            ProSeg's output ``qv`` values (for example, ``transcript_score``).
        platform: Optional source platform recorded in MerXen schema metadata.

    Returns:
        The latest_path where the converted zarr was written.
    """
    raw_path = Path(raw_path)
    latest_path = Path(latest_path)

    log_status(f"Converting to latest SpatialData layout: {raw_path} -> {latest_path}")
    if latest_path.exists():
        shutil.rmtree(latest_path)

    sdata = sd.read_zarr(raw_path)
    if all(hasattr(sdata, attribute) for attribute in ("attrs", "shapes", "tables")):
        upgrade_spatialdata_contract_in_memory(
            sdata,
            quality_column_alias=quality_column_alias,
            platform=platform,
        )
    else:
        for points_key in list(sdata.points):
            points = normalize_points_for_latest_write(
                sdata.points[points_key],
                points_key=points_key,
            )
            if quality_column_alias is not None and "qv" in points.columns:
                points[quality_column_alias] = points["qv"]
            sdata.points[points_key] = points

    write_spatialdata_zarr(sdata, latest_path)
    _copy_non_spatialdata_sidecars(raw_path, latest_path)

    del sdata
    force_release(note="after latest SpatialData write")
    return latest_path


def upgrade_spatialdata_contract(
    zarr_path: Path | str,
    *,
    quality_column_alias: str | None = None,
    platform: str | None = None,
) -> bool:
    """Atomically upgrade an existing store to the current MerXen contract.

    The store write lock is held from the read across the full rewrite and the
    directory swap, so no other writer's changes land in the store being
    replaced (they would be lost with the old copy).
    """
    requested_path = Path(zarr_path)
    path = requested_path.resolve() if requested_path.is_symlink() else requested_path
    with spatialdata_write_lock(path):
        return _upgrade_spatialdata_contract_locked(
            path,
            quality_column_alias=quality_column_alias,
            platform=platform,
        )


def _upgrade_spatialdata_contract_locked(
    path: Path,
    *,
    quality_column_alias: str | None,
    platform: str | None,
) -> bool:
    """Rewrite and swap one store; the caller holds its write lock."""
    sdata_obj = sd.read_zarr(path)
    changed = upgrade_spatialdata_contract_in_memory(
        sdata_obj,
        quality_column_alias=quality_column_alias,
        platform=platform,
    )
    if not changed:
        return False

    token = uuid.uuid4().hex
    temp_path = path.parent / f".{path.name}.merxen-upgrade-{token}"
    backup_path = path.parent / f".{path.name}.merxen-backup-{token}"
    try:
        write_spatialdata_zarr(sdata_obj, temp_path)
        _copy_non_spatialdata_sidecars(path, temp_path)
        reloaded = sd.read_zarr(temp_path)
        validate_merxen_schema(reloaded, deep=False)
        os.replace(path, backup_path)
        try:
            os.replace(temp_path, path)
        except Exception:
            os.replace(backup_path, path)
            raise
        remove_path(backup_path)
    except Exception:
        if temp_path.exists() or temp_path.is_symlink():
            remove_path(temp_path)
        raise
    finally:
        del sdata_obj
        force_release(note="after SpatialData contract upgrade")
    return True


def _copy_non_spatialdata_sidecars(source: Path, destination: Path) -> None:
    """Preserve transform/spec files and other non-element payloads on rewrite."""
    if not source.exists():
        return
    element_roots = {"images", "labels", "points", "shapes", "tables"}
    metadata_names = {"zarr.json", ".zattrs", ".zgroup", ".zmetadata"}
    for child in source.iterdir():
        if child.name in element_roots or child.name in metadata_names:
            continue
        target = destination / child.name
        if child.is_dir():
            shutil.copytree(child, target, dirs_exist_ok=True)
        else:
            shutil.copy2(child, target)
