"""Header check of a safetensors file without torch (stdlib only: the registry's availability check imports this).

The file layout is 8 bytes (little endian) with the header length, the JSON header, then the tensor bytes. The header
gives every tensor's dtype, shape and byte range. `read_header` rejects a file whose size does not match what the header
declares (truncated, extended, ranges outside the file, size different from shape x dtype), naming the file and the
tensor, like the reference reader of the safetensors package (which also requires the ranges to tile the data).
"""
import json
import os
import struct

# bytes per element of the dtypes the TripoSG loader supports (stages/triposg/pipeline.py)
ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}
MAX_HEADER = 100 * 1024 * 1024      # same bound as the safetensors package


class BadSafetensors(ValueError):
    pass


def read_header(path, size=None):
    """(header, base): `header` maps tensor name -> {"dtype", "shape", "data_offsets"} (without `__metadata__`), `base`
    is the byte offset of the data section. Raises BadSafetensors, with the file name, when the file is inconsistent."""
    name = os.path.basename(str(path))
    size = os.path.getsize(path) if size is None else size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise BadSafetensors(f"{name}: file too short ({size} bytes) for a safetensors header")
        n = struct.unpack("<Q", raw)[0]
        if n > MAX_HEADER or 8 + n > size:
            raise BadSafetensors(f"{name}: header of {n} bytes does not fit in the {size}-byte file (truncated or not "
                                 "a safetensors file)")
        try:
            header = json.loads(f.read(n))
        except ValueError as e:
            raise BadSafetensors(f"{name}: unreadable header ({e})") from None
    if not isinstance(header, dict):
        raise BadSafetensors(f"{name}: header is not a JSON object")
    header.pop("__metadata__", None)
    base, data = 8 + n, size - 8 - n
    end = 0
    try:
        order = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
    except (KeyError, TypeError, IndexError):
        raise BadSafetensors(f"{name}: a tensor has no valid data_offsets in the header") from None
    for k, info in order:
        try:
            dtype, shape, (a, b) = info["dtype"], info["shape"], info["data_offsets"]
        except (KeyError, TypeError, ValueError):
            raise BadSafetensors(f"{name}: tensor {k!r} has an incomplete header entry") from None
        if dtype not in ITEMSIZE:
            raise BadSafetensors(f"{name}: tensor {k!r} has unsupported dtype {dtype}")
        expect = ITEMSIZE[dtype]
        for d in shape:
            expect *= d
        if a != end or b < a:
            raise BadSafetensors(f"{name}: tensor {k!r} has data offsets {a}..{b} where {end} was expected "
                                 "(overlap or gap)")
        if b > data:
            raise BadSafetensors(f"{name}: tensor {k!r} ends at byte {b} of the data section but the file holds only "
                                 f"{data} (file truncated: {size} bytes)")
        if b - a != expect:
            raise BadSafetensors(f"{name}: tensor {k!r} spans {b - a} bytes, shape {list(shape)} {dtype} needs {expect}")
        end = b
    if end != data:
        raise BadSafetensors(f"{name}: the header covers {end} data bytes but the file holds {data}")
    return header, base
