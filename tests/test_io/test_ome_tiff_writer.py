"""Tests for the streaming pyramidal OME-TIFF writer."""

from __future__ import annotations

import errno
import mmap
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

import merxen
from merxen.io import ome_tiff_writer
from merxen.io.ome_tiff import open_ome_tiff_level, read_ome_tiff_info
from merxen.io.ome_tiff_writer import (
    OmeTiffWriteResult,
    downsample_2x2,
    pyramid_level_shapes,
    write_pyramidal_ome_tiff,
)
from merxen.manual_registration.schema import file_fingerprint

REPO = Path(__file__).resolve().parents[2]


def array_reader(array: np.ndarray) -> Callable[[int, int, int], np.ndarray]:
    return lambda c, y0, h: array[c, y0 : y0 + h].copy()


def ref_levels(array: np.ndarray, n_sub: int) -> list[np.ndarray]:
    """Independent reference pyramid: edge pad, (sum + 2) // 4 in uint64, recursive."""
    levels = [array]
    for _ in range(n_sub):
        out = []
        for plane in levels[-1]:
            h, w = plane.shape
            padded = np.pad(plane, ((0, h % 2), (0, w % 2)), mode="edge")
            total = np.zeros((padded.shape[0] // 2, padded.shape[1] // 2), np.uint64)
            for dy in (0, 1):
                for dx in (0, 1):
                    total += padded[dy::2, dx::2].astype(np.uint64)
            out.append(((total + 2) // 4).astype(array.dtype))
        levels.append(np.stack(out))
    return levels


def make_array(shape: tuple[int, int, int], dtype: str = "uint16") -> np.ndarray:
    rng = np.random.default_rng(0)
    info = np.iinfo(dtype)
    return rng.integers(0, int(info.max) + 1, size=shape).astype(dtype)


def small_write(path: Path, array: np.ndarray, **kwargs: Any) -> OmeTiffWriteResult:
    options = {
        "tile_size": 64,
        "band_height": 128,
        "min_level_size": 64,
        "pixel_size_um": 0.5,
        "image_name": "fixture_moving",
        "workers": 2,
        "channel_names": [f"ch{i}" for i in range(array.shape[0])],
    }
    options.update(kwargs)
    return write_pyramidal_ome_tiff(
        array_reader(array),
        shape_cyx=array.shape,
        dtype=array.dtype,
        output_path=path,
        **options,
    )


def test_pyramid_level_shapes() -> None:
    big = pyramid_level_shapes((55012, 76544), min_level_size=1024)
    assert len(big) == 8 and big[-1] == (430, 598)
    big = pyramid_level_shapes((61003, 80112), min_level_size=1024)
    assert len(big) == 8 and big[-1] == (477, 626)
    assert pyramid_level_shapes((300, 500), min_level_size=64) == (
        (300, 500),
        (150, 250),
        (75, 125),
        (38, 63),
    )
    assert pyramid_level_shapes((257, 129), min_level_size=16) == (
        (257, 129),
        (129, 65),
        (65, 33),
        (33, 17),
        (17, 9),
        (9, 5),
    )
    assert pyramid_level_shapes((40, 40), min_level_size=64) == ((40, 40),)


def test_downsample_2x2_values() -> None:
    u16 = np.uint16
    assert downsample_2x2(np.array([[1, 2], [3, 5]], u16)).tolist() == [[3]]
    assert downsample_2x2(np.array([[0, 1], [1, 1]], u16)).tolist() == [[1]]
    odd = np.arange(9, dtype=u16).reshape(3, 3)
    assert downsample_2x2(odd).tolist() == [[2, 4], [7, 8]]
    assert downsample_2x2(np.array([[1, 2], [3, 5]], np.float32)).tolist() == [[2.75]]
    out = downsample_2x2(np.array([[-3, -2], [-1, -1]], np.int16))
    assert out.tolist() == [[-2]] and out.dtype == np.int16
    full = downsample_2x2(np.full((2, 2), 65535, u16))
    assert full.tolist() == [[65535]] and full.dtype == u16


def test_round_trip_uint16(tmp_path: Path) -> None:
    array = make_array((2, 300, 500))
    out = tmp_path / "out.ome.tif"
    result = small_write(out, array, channel_names=["DAPI", "AF568"])
    expected_shapes = ((300, 500), (150, 250), (75, 125), (38, 63))
    assert result.level_shapes_yx == expected_shapes
    assert result.shape_cyx == (2, 300, 500)
    assert result.bytes_written == out.stat().st_size

    info = read_ome_tiff_info(out)
    assert info.axes == "CYX"
    assert info.level_shapes_cyx == tuple((2, *s) for s in expected_shapes)
    assert info.channel_names == ("DAPI", "AF568")
    assert info.pixel_size_um == pytest.approx((0.5, 0.5))
    assert info.dtype == "uint16"
    for k, expected in enumerate(ref_levels(array, 3)):
        got = open_ome_tiff_level(info, k).values
        assert np.array_equal(got, expected), f"level {k}"

    with tifffile.TiffFile(out) as tif:
        assert tif.is_bigtiff
        page = tif.pages[0]
        assert page.is_tiled
        assert page.tilewidth == page.tilelength == 64
        assert page.compression == 8
        xml = tif.ome_metadata
    assert 'Name="fixture_moving"' in xml
    # Fingerprints of stored files depend on this exact label.
    assert 'Creator="merxen 0.1.0"' in xml
    assert not list(tmp_path.glob("*.partial-*"))
    assert not list(tmp_path.glob(".ome-tiff-levels-*"))


def test_the_file_does_not_depend_on_the_merxen_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    array = make_array((1, 120, 90))
    fingerprints = set()
    for version in ("0.1.0", "1.1.1", "12.10.3"):
        monkeypatch.setattr(merxen, "__version__", version)
        out = tmp_path / f"{version}.ome.tif"
        small_write(out, array)
        fingerprints.add(file_fingerprint(out))

    assert len(fingerprints) == 1


def test_odd_shape_single_channel(tmp_path: Path) -> None:
    array = make_array((1, 257, 129))
    out = tmp_path / "odd.ome.tif"
    result = small_write(out, array, tile_size=16, band_height=32, min_level_size=16)
    assert len(result.level_shapes_yx) == 6
    info = read_ome_tiff_info(out)
    assert info.level_shapes_cyx[0] == (1, 257, 129)
    for k, expected in enumerate(ref_levels(array, 5)):
        assert np.array_equal(open_ome_tiff_level(info, k).values, expected)


def test_float32_levels(tmp_path: Path) -> None:
    array = np.random.default_rng(1).random((1, 64, 96)).astype(np.float32)
    out = tmp_path / "f.ome.tif"
    small_write(out, array, tile_size=16, band_height=32, min_level_size=16)
    info = read_ome_tiff_info(out)
    level = array[0].astype(np.float64)
    for k in range(len(info.level_shapes_cyx)):
        got = open_ome_tiff_level(info, k).values[0]
        assert got.dtype == np.float32
        assert np.array_equal(got, level.astype(np.float32))
        level = level.reshape(level.shape[0] // 2, 2, level.shape[1] // 2, 2).mean(
            axis=(1, 3)
        )
        level = level.astype(np.float32).astype(np.float64)


def test_single_level(tmp_path: Path) -> None:
    array = make_array((1, 40, 40))
    out = tmp_path / "one.ome.tif"
    result = small_write(out, array, tile_size=16, band_height=32, min_level_size=64)
    assert result.level_shapes_yx == ((40, 40),)
    assert read_ome_tiff_info(out).is_pyramidal is False


def random_array(shape: tuple[int, int, int], dtype: str, seed: int = 0) -> np.ndarray:
    """Random data over the whole range of an integer dtype (unit range for floats)."""
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return rng.random(shape).astype(dtype)
    info = np.iinfo(dtype)
    values = rng.integers(info.min, int(info.max) + 1, size=shape, dtype=np.int64)
    return values.astype(dtype)


def reference_pyramid(array: np.ndarray, n_sub: int) -> list[np.ndarray]:
    """``downsample_2x2`` applied level by level to the whole array."""
    levels = [array]
    for _ in range(n_sub):
        levels.append(np.stack([downsample_2x2(plane) for plane in levels[-1]]))
    return levels


def levels_by_tifffile(path: Path) -> list[np.ndarray]:
    with tifffile.TiffFile(path) as tif:
        return [level.asarray() for level in tif.series[0].levels]


@pytest.mark.parametrize("dtype", sorted(ome_tiff_writer.SUPPORTED_DTYPES))
def test_every_level_equals_the_numpy_reference(tmp_path: Path, dtype: str) -> None:
    # Two channels, sizes that are no multiple of the tile, bands taller than a
    # tile, five reduced levels: every reduced level goes through a scratch file.
    array = random_array((2, 300, 330), dtype)
    out = tmp_path / "out.ome.tif"
    result = small_write(
        out, array, tile_size=64, band_height=128, min_level_size=16, workers=2
    )
    assert len(result.level_shapes_yx) == 6
    expected = reference_pyramid(array, 5)
    got = levels_by_tifffile(out)
    assert len(got) == len(expected)
    for k, (level, want) in enumerate(zip(got, expected, strict=True)):
        assert level.dtype == want.dtype, k
        assert np.array_equal(level, want), f"level {k}"


def test_a_last_band_shorter_than_a_tile_row_is_stored(tmp_path: Path) -> None:
    # 70 rows in bands of 64: the second band has 6 rows, and the 35-row first
    # reduced level is read back as strips of 16, 16 and 3 rows.
    array = random_array((2, 70, 50), "uint16", seed=5)
    out = tmp_path / "short.ome.tif"
    result = small_write(out, array, tile_size=16, band_height=64, min_level_size=16)
    assert result.level_shapes_yx == ((70, 50), (35, 25), (18, 13), (9, 7))
    expected = reference_pyramid(array, 3)
    for k, (level, want) in enumerate(
        zip(levels_by_tifffile(out), expected, strict=True)
    ):
        assert np.array_equal(level, want), f"level {k}"


def test_no_memory_map_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the writer must not memory-map a file")

    monkeypatch.setattr(np.lib.format, "open_memmap", forbidden)
    monkeypatch.setattr(np, "memmap", forbidden)
    monkeypatch.setattr(mmap, "mmap", forbidden)
    array = random_array((2, 200, 150), "uint16", seed=2)
    scratch = tmp_path / "scratch"
    seen: list[str] = []

    def read_band(c: int, y0: int, h: int) -> np.ndarray:
        seen.extend(p.suffix for p in scratch.rglob("*") if p.is_file())
        return array[c, y0 : y0 + h].copy()

    out = tmp_path / "out.ome.tif"
    write_pyramidal_ome_tiff(
        read_band,
        shape_cyx=array.shape,
        dtype=array.dtype,
        channel_names=["a", "b"],
        pixel_size_um=0.5,
        image_name="x",
        output_path=out,
        tile_size=16,
        band_height=64,
        min_level_size=16,
        tmp_dir=scratch,
    )
    assert seen and ".npy" not in seen  # scratch files existed, none a .npy
    for k, (level, want) in enumerate(
        zip(levels_by_tifffile(out), reference_pyramid(array, 4), strict=True)
    ):
        assert np.array_equal(level, want), f"level {k}"
    assert list(scratch.iterdir()) == []


def test_short_reads_and_writes_are_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    array = random_array((2, 130, 97), "uint16", seed=4)
    plain = tmp_path / "plain.ome.tif"
    small_write(plain, array, tile_size=16, band_height=64, min_level_size=16)

    real_pwrite, real_preadv = os.pwrite, os.preadv
    calls = {"pwrite": 0, "preadv": 0}

    def short_pwrite(fd: int, data: Any, offset: int) -> int:
        calls["pwrite"] += 1
        return real_pwrite(fd, memoryview(data)[:999], offset)  # odd: splits items

    def short_preadv(fd: int, buffers: Any, offset: int) -> int:
        calls["preadv"] += 1
        return real_preadv(fd, [memoryview(buffers[0])[:999]], offset)

    monkeypatch.setattr(os, "pwrite", short_pwrite)
    monkeypatch.setattr(os, "preadv", short_preadv)
    chopped = tmp_path / "chopped.ome.tif"
    small_write(chopped, array, tile_size=16, band_height=64, min_level_size=16)
    assert calls["pwrite"] > 20 and calls["preadv"] > 20
    assert chopped.read_bytes() == plain.read_bytes()


def open_file_descriptors() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        pytest.skip("needs /proc/self/fd")


def test_a_zero_byte_read_is_an_error_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    array = random_array((2, 130, 97), "uint16", seed=4)
    real_preadv = os.preadv
    reads = []

    def failing_once(fd: int, buffers: Any, offset: int) -> int:
        reads.append(offset)
        return 0 if len(reads) == 1 else real_preadv(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", failing_once)
    out = tmp_path / "out.ome.tif"
    scratch = tmp_path / "scratch"
    descriptors = open_file_descriptors()
    with pytest.raises(RuntimeError, match="short read"):
        small_write(
            out,
            array,
            tile_size=16,
            band_height=64,
            min_level_size=16,
            tmp_dir=scratch,
        )
    assert reads
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial-*"))
    assert list(scratch.iterdir()) == []
    assert open_file_descriptors() == descriptors


def test_a_write_that_makes_no_progress_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "pwrite", lambda fd, data, offset: 0)
    out = tmp_path / "out.ome.tif"
    scratch = tmp_path / "scratch"
    with pytest.raises(RuntimeError, match="short write"):
        small_write(
            out,
            random_array((1, 100, 100), "uint16"),
            tile_size=16,
            band_height=64,
            min_level_size=16,
            tmp_dir=scratch,
        )
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial-*"))
    assert list(scratch.iterdir()) == []


def test_a_reduced_block_that_does_not_fit_its_level_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        ome_tiff_writer,
        "downsample_2x2",
        lambda array: np.zeros(
            (array.shape[0] // 2, array.shape[1] // 2 + 1), array.dtype
        ),
    )
    out = tmp_path / "out.ome.tif"
    with pytest.raises(RuntimeError, match="do not fit level 1"):
        small_write(
            out,
            random_array((1, 100, 100), "uint16"),
            tile_size=16,
            band_height=64,
            min_level_size=16,
        )
    assert not out.exists()
    assert not list(tmp_path.glob(".ome-tiff-levels-*"))


def test_deterministic_bytes(tmp_path: Path) -> None:
    array = make_array((2, 200, 300))
    a, b, c = (tmp_path / f"{n}.ome.tif" for n in "abc")
    small_write(a, array, workers=1)
    small_write(b, array, workers=3)
    small_write(c, array, workers=3)
    assert a.read_bytes() == b.read_bytes() == c.read_bytes()
    with tifffile.TiffFile(a) as tif:
        assert "UUID" in tif.ome_metadata
        assert "urn:uuid:" in tif.ome_metadata


def test_atomic_replace(tmp_path: Path) -> None:
    first = make_array((1, 100, 100))
    second = (first // 2).astype(np.uint16)
    out = tmp_path / "out.ome.tif"
    small_write(out, first)
    small_write(out, second)
    info = read_ome_tiff_info(out)
    assert np.array_equal(open_ome_tiff_level(info, 0).values, second)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.ome.tif"]


def test_failure_mid_write_leaves_nothing(tmp_path: Path) -> None:
    array = make_array((1, 300, 100))
    calls = []

    def failing(c: int, y0: int, h: int) -> np.ndarray:
        calls.append((c, y0))
        if len(calls) == 3:
            raise RuntimeError("boom")
        return array[c, y0 : y0 + h].copy()

    out = tmp_path / "out.ome.tif"
    scratch = tmp_path / "t"
    with pytest.raises(RuntimeError, match="boom"):
        write_pyramidal_ome_tiff(
            failing,
            shape_cyx=array.shape,
            dtype=array.dtype,
            channel_names=["a"],
            pixel_size_um=0.5,
            image_name="x",
            output_path=out,
            tile_size=16,
            band_height=64,
            min_level_size=16,
            tmp_dir=scratch,
        )
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial-*"))
    assert list(scratch.iterdir()) == []


def test_wrong_band_contract(tmp_path: Path) -> None:
    array = make_array((1, 100, 100))
    with pytest.raises(RuntimeError, match=r"expected \(100, 100\) uint16"):
        write_pyramidal_ome_tiff(
            lambda c, y0, h: np.zeros((h, 99), np.uint16),
            shape_cyx=array.shape,
            dtype="uint16",
            channel_names=["a"],
            pixel_size_um=0.5,
            image_name="x",
            output_path=tmp_path / "o.ome.tif",
            tile_size=16,
            band_height=128,
            min_level_size=16,
        )
    with pytest.raises(RuntimeError, match="uint16"):
        write_pyramidal_ome_tiff(
            lambda c, y0, h: np.zeros((h, 100), np.uint8),
            shape_cyx=array.shape,
            dtype="uint16",
            channel_names=["a"],
            pixel_size_um=0.5,
            image_name="x",
            output_path=tmp_path / "o.ome.tif",
            tile_size=16,
            band_height=128,
            min_level_size=16,
        )
    assert not (tmp_path / "o.ome.tif").exists()


def test_disk_space_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ome_tiff_writer, "_free_bytes", lambda p: 0)
    out = tmp_path / "new" / "out.ome.tif"
    with pytest.raises(OSError, match="not enough free space") as caught:
        small_write(out, make_array((1, 64, 64)))
    assert caught.value.errno == errno.ENOSPC
    assert not (tmp_path / "new").exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"channel_names": ["a"]}, "channel name"),
        ({"channel_names": ["DAPI", "dapi"]}, "unique"),
        ({"band_height": 100}, "multiple of tile_size"),
        ({"tile_size": 24}, "multiple of 16"),
        ({"output_path": "out.tif"}, r"\.ome\.tif"),
        ({"compression": "lzw"}, "compression"),
        ({"compression_level": 10}, "0-9"),
        ({"channel_metadata": [{"Color": 1}, {"Color": 2}]}, "Color"),
        ({"pixel_size_um": 0.0}, "pixel_size_um"),
        ({"workers": 0}, "workers"),
    ],
)
def test_validation_errors(tmp_path: Path, kwargs: dict, match: str) -> None:
    array = make_array((2, 64, 64))
    kwargs = dict(kwargs)
    name = kwargs.pop("output_path", "out.ome.tif")
    with pytest.raises(ValueError, match=match):
        small_write(tmp_path / name, array, **kwargs)
    assert list(tmp_path.iterdir()) == []


def test_band_height_must_cover_levels(tmp_path: Path) -> None:
    array = make_array((1, 257, 129))
    with pytest.raises(ValueError, match="multiple of 2\\*\\*5"):
        small_write(
            tmp_path / "o.ome.tif",
            array,
            tile_size=16,
            band_height=16,
            min_level_size=16,
        )


def test_channel_metadata(tmp_path: Path) -> None:
    array = make_array((2, 64, 64))
    out = tmp_path / "m.ome.tif"
    small_write(
        out,
        array,
        channel_names=["DAPI", "AF568"],
        channel_metadata=[
            {"Fluor": "DAPI", "EmissionWavelength": 465.0},
            {"Fluor": "Alexa Fluor 568", "EmissionWavelength": None},
        ],
    )
    with tifffile.TiffFile(out) as tif:
        xml = tif.ome_metadata
    assert 'Fluor="Alexa Fluor 568"' in xml
    assert "EmissionWavelength" not in xml

    full = tmp_path / "full.ome.tif"
    small_write(
        full,
        array,
        channel_names=["DAPI", "AF568"],
        channel_metadata=[
            {"Fluor": "DAPI", "EmissionWavelength": 465.0},
            {"Fluor": "Alexa Fluor 568", "EmissionWavelength": 603.0},
        ],
    )
    with tifffile.TiffFile(full) as tif:
        xml = tif.ome_metadata
    assert 'EmissionWavelength="465.0"' in xml


def test_compression_choices(tmp_path: Path) -> None:
    array = make_array((1, 64, 64))
    none = tmp_path / "n.ome.tif"
    small_write(none, array, compression="none")
    with tifffile.TiffFile(none) as tif:
        assert tif.pages[0].compression == 1
    zstd = tmp_path / "z.ome.tif"
    small_write(zstd, array, compression="zstd", compression_level=3)
    with tifffile.TiffFile(zstd) as tif:
        assert tif.pages[0].compression == 50000
    info = read_ome_tiff_info(zstd)
    assert np.array_equal(open_ome_tiff_level(info, 0).values, array)


def test_import_isolation() -> None:
    code = textwrap.dedent(
        """
        import sys
        BLOCKED = {"pydantic", "click", "dask", "xarray", "zarr", "ome_types",
                   "scipy", "pandas", "anndata", "spatialdata", "squidpy",
                   "torch", "czifile"}

        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BLOCKED:
                    raise ImportError(f"blocked import of {name}")
                return None

        sys.meta_path.insert(0, Blocker())
        import merxen.io.ome_tiff_writer
        import merxen.io.czi
        """
    )
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
