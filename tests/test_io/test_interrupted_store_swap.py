"""The store lock undoes a swap of store parts that was cut off.

The kill itself, with a real process, is tested with its writer
(``tests/test_ccf_registration/test_stage_store.py``); here are the states a
kill, or a kill of the recovery, can leave.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from spatialdata import datasets

from merxen.io.spatialdata_io import (
    SWAP_JOURNAL_NAME,
    recover_interrupted_element_writes,
    recover_interrupted_swap,
    spatialdata_write_lock,
    store_swap_dir,
)

OBS = "tables/table/obs"
NEW_FOLDER = "extra_folder"


@pytest.fixture
def store(tmp_path: Path) -> Path:
    path = tmp_path / "latest.zarr"
    datasets.blobs().write(path)
    return path


def _listing(folder: Path) -> list[str]:
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))


def _journal(store: Path, *parts: tuple[str, str, bool]) -> Path:
    staging = store_swap_dir(store)
    staging.mkdir()
    entries = [
        {"target": target, "backup": backup, "existed": existed}
        for target, backup, existed in parts
    ]
    (staging / SWAP_JOURNAL_NAME).write_text(json.dumps({"parts": entries}))
    return staging


def test_lock_changes_nothing_without_a_swap_folder(store: Path) -> None:
    before = _listing(store)
    content = (store / "zarr.json").read_bytes()
    assert recover_interrupted_swap(store) == []
    with spatialdata_write_lock(store):
        pass
    assert _listing(store) == before
    assert (store / "zarr.json").read_bytes() == content


def test_folder_without_a_journal_is_only_deleted(store: Path) -> None:
    before = _listing(store)
    staging = store_swap_dir(store)
    staging.mkdir()
    (staging / "half.parquet").write_bytes(b"x")
    other = store_swap_dir(store.with_name("other.zarr"))
    other.mkdir()
    with spatialdata_write_lock(store):
        pass
    assert not staging.exists()
    assert other.is_dir()
    assert _listing(store) == before


@pytest.mark.parametrize("new_in_place", [False, True])
def test_lock_puts_old_parts_back_and_removes_new_ones(
    store: Path, new_in_place: bool
) -> None:
    before = _listing(store)
    staging = _journal(store, (OBS, "backup-0", True), (NEW_FOLDER, "backup-1", False))
    (store / OBS).rename(staging / "backup-0")
    if new_in_place:
        (store / OBS).mkdir()
        (store / NEW_FOLDER).mkdir()
    with spatialdata_write_lock(store):
        assert _listing(store) == before
    assert not staging.exists()


def test_parts_the_swap_did_not_reach_or_already_restored_stay(store: Path) -> None:
    before = _listing(store)
    staging = _journal(store, (OBS, "backup-0", True), (NEW_FOLDER, "backup-1", False))
    assert recover_interrupted_swap(store) == []
    assert _listing(store) == before
    assert not staging.exists()


def test_deleted_element_or_store_does_not_block_the_lock(store: Path) -> None:
    staging = _journal(store, ("tables/gone/obs", "backup-0", True))
    (staging / "backup-0").mkdir()
    assert recover_interrupted_swap(store) == []
    assert not (store / "tables/gone").exists()

    absent = store.with_name("absent.zarr")
    _journal(absent, (OBS, "backup-0", True))
    with spatialdata_write_lock(absent):
        pass
    assert not absent.exists()
    assert not store_swap_dir(absent).exists()


@pytest.mark.parametrize(
    "content",
    [
        "{",
        json.dumps(
            {"parts": [{"target": "../x", "backup": "backup-0", "existed": True}]}
        ),
        json.dumps({"parts": [{"target": OBS, "backup": "../x", "existed": True}]}),
    ],
)
def test_damaged_journal_is_refused_and_keeps_the_backups(
    store: Path, content: str
) -> None:
    staging = _journal(store)
    (staging / SWAP_JOURNAL_NAME).write_text(content)
    (staging / "backup-0").mkdir()
    before = _listing(store)
    with pytest.raises(RuntimeError), spatialdata_write_lock(store):
        pass
    assert (staging / "backup-0").is_dir()
    assert _listing(store) == before


def test_recovery_of_one_element_leaves_a_running_swap_alone(store: Path) -> None:
    """Element writers call it without the lock."""
    staging = _journal(store, (OBS, "backup-0", True))
    recover_interrupted_element_writes(
        store, element_type="tables", element_key="table"
    )
    assert (staging / SWAP_JOURNAL_NAME).is_file()
