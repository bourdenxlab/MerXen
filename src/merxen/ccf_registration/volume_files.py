"""Minimal readers for the gzipped NIfTI and NRRD volumes of the Allen CCF.

Only the plain variants these files use are supported, which avoids two extra
dependencies. Spatial headers are ignored on purpose: the published ones
disagree, while the array axes of all files are ``[ap, dv, ml]``.
"""

from __future__ import annotations

import gzip
import struct
import zlib
from pathlib import Path

import numpy as np

_NIFTI_TYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 512: "u2", 768: "u4"}
_NRRD_TYPES = {
    "uint8": "u1",
    "unsigned char": "u1",
    "uchar": "u1",
    "uint16": "u2",
    "unsigned short": "u2",
    "ushort": "u2",
    "uint32": "u4",
    "unsigned int": "u4",
    "uint": "u4",
    "float": "f4",
    "double": "f8",
}


def read_nifti(path: Path | str) -> np.ndarray:
    """Read a gzipped single-file NIfTI-1 volume.

    Args:
        path: ``.nii.gz`` file.

    Returns:
        The array in file axis order.

    Raises:
        ValueError: If the file is not a supported NIfTI-1 file.
    """
    with gzip.open(path, "rb") as stream:
        header = stream.read(348)
        order = "<" if struct.unpack("<i", header[:4])[0] == 348 else ">"
        if struct.unpack(order + "i", header[:4])[0] != 348:
            raise ValueError(f"Not a NIfTI-1 file: {path}")
        dims = struct.unpack(order + "8h", header[40:56])
        code = struct.unpack(order + "h", header[70:72])[0]
        offset = int(struct.unpack(order + "f", header[108:112])[0])
        if code not in _NIFTI_TYPES:
            raise ValueError(f"Unsupported NIfTI data type {code}: {path}")
        stream.read(offset - 348)
        data = stream.read()
    shape = tuple(int(size) for size in dims[1 : dims[0] + 1])
    return np.frombuffer(data, order + _NIFTI_TYPES[code]).reshape(shape, order="F")


def read_nrrd(path: Path | str) -> np.ndarray:
    """Read a NRRD volume with attached raw or gzip data.

    Args:
        path: ``.nrrd`` file.

    Returns:
        The array in file axis order.

    Raises:
        ValueError: If the file is not a supported NRRD file.
    """
    content = Path(path).read_bytes()
    if not content.startswith(b"NRRD"):
        raise ValueError(f"Not a NRRD file: {path}")
    end = content.index(b"\n\n")
    fields = {}
    for line in content[:end].decode("ascii").splitlines()[1:]:
        if not line.startswith("#") and ": " in line:
            key, value = line.split(": ", 1)
            fields[key.strip().lower()] = value.strip()
    encoding = fields.get("encoding", "raw").lower()
    data = memoryview(content)[end + 2 :]
    if encoding in {"gzip", "gz"}:
        raw: bytes | memoryview = zlib.decompress(data, wbits=31)
    elif encoding == "raw":
        raw = data
    else:
        raise ValueError(f"Unsupported NRRD encoding {encoding!r}: {path}")
    kind = _NRRD_TYPES.get(fields["type"].lower())
    if kind is None:
        raise ValueError(f"Unsupported NRRD type {fields['type']!r}: {path}")
    order = ">" if fields.get("endian", "little") == "big" else "<"
    shape = tuple(int(size) for size in fields["sizes"].split())
    return np.frombuffer(raw, order + kind).reshape(shape, order="F")
