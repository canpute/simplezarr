import json
import os
import shutil
import tempfile

import pytest
import numpy as np

from simplezarr import MemoryStore, ZarrArray, ZarrGroup, open_zarr
from simplezarr.stores import ReadableStore
from simplezarr.utils.shards import make_sharded, make_unsharded
from simplezarr.utils.write_multiscale import PyramidData, write_ome_zarr_pyramid


def _keys(store, prefix=""):
    """All keys in the store, except metadata files."""
    p = prefix + "/" if prefix else "/"
    return sorted(k for k in store.list_prefix(p) if not k.endswith("zarr.json"))


def _has(store, key):
    try:
        store.get(key)
        return True
    except FileNotFoundError:
        return False


def _data(arr):
    return np.asarray(arr[...].get_now())


def _make_test_array(store, path="arr", shape=(8, 8), chunk_shape=(2, 2), sep="/"):
    """Create an array with all chunks written, except (3, 3). Returns (array, data)."""
    arr = ZarrArray.create(
        store,
        path,
        shape,
        "uint16",
        chunk_shape=chunk_shape,
        fill_value=0,
        chunk_path_separator=sep,
    )
    rng = np.random.default_rng(42)
    grid = tuple(-(-s // c) for s, c in zip(shape, chunk_shape, strict=True))
    for index in np.ndindex(*grid):
        if index == (grid[0] - 1,) * len(grid):
            continue  # leave the last chunk missing
        arr.set_chunk_now(
            tuple(index), rng.integers(0, 1000, chunk_shape, dtype=np.uint16)
        )
    return arr, _data(arr)


def _metadata(store, path="arr"):
    return json.loads(store.get((path + "/" if path else "") + "zarr.json").decode())


# %%%%% make_sharded / make_unsharded on a single array


def test_shard_unshard_array_roundtrip():
    s = MemoryStore()
    _arr, expected = _make_test_array(s)

    arr2 = make_sharded(open_zarr(s, "arr"), (4, 4))
    assert isinstance(arr2, ZarrArray)
    assert arr2.is_sharded
    assert arr2.shard_shape == (4, 4)
    assert arr2.chunk_shape == (2, 2)
    # Only shard keys remain (2x2 grid of shards)
    assert _keys(s) == ["arr/c/0/0", "arr/c/0/1", "arr/c/1/0", "arr/c/1/1"]
    # Metadata: shard shape in the chunk grid, sharding codec wrapping the inner codecs
    meta = _metadata(s)
    assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [4, 4]
    assert meta["codecs"][0]["name"] == "sharding_indexed"
    assert meta["codecs"][0]["configuration"]["chunk_shape"] == [2, 2]
    assert meta["codecs"][0]["configuration"]["codecs"] == [
        {"name": "bytes", "configuration": {"endian": "little"}},
        {"name": "zstd", "configuration": {"level": 7, "checksum": True}},
    ]
    # Data is unchanged, and the missing chunk reads as fill value
    assert np.array_equal(_data(arr2), expected)
    assert np.all(_data(arr2)[6:8, 6:8] == 0)

    arr3 = make_unsharded(arr2)
    assert isinstance(arr3, ZarrArray)
    assert not arr3.is_sharded
    assert arr3.chunk_shape == (2, 2)
    # The original chunk keys are back, except the missing one
    expected_keys = [f"arr/c/{i}/{j}" for i in range(4) for j in range(4)]
    expected_keys.remove("arr/c/3/3")
    assert _keys(s) == sorted(expected_keys)
    meta = _metadata(s)
    assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [2, 2]
    assert all(c["name"] != "sharding_indexed" for c in meta["codecs"])
    assert np.array_equal(_data(arr3), expected)
    assert not _has(s, "arr/c/3/3")


def test_shard_unshard_sparse_array():
    # Only one chunk exists; shards that would be fully missing must not be stored
    s = MemoryStore()
    arr = ZarrArray.create(s, "arr", (8, 8), "uint16", chunk_shape=(2, 2), fill_value=0)
    arr.set_chunk_now((0, 0), np.full((2, 2), 42, dtype=np.uint16))
    expected = _data(arr)

    arr2 = make_sharded(open_zarr(s, "arr"), (8, 8))  # one shard for the whole array
    assert arr2.is_sharded
    assert arr2.shard_shape == (8, 8)
    assert _keys(s) == ["arr/c/0/0"]
    assert np.array_equal(_data(arr2), expected)

    arr3 = make_unsharded(arr2)
    assert not arr3.is_sharded
    assert _keys(s) == ["arr/c/0/0"]
    assert np.array_equal(_data(arr3), expected)


def test_shard_unshard_partial_shard():
    # A shard in which only some chunks are present
    s = MemoryStore()
    arr = ZarrArray.create(s, "arr", (8, 8), "uint16", chunk_shape=(2, 2), fill_value=0)
    arr.set_chunk_now((0, 0), np.full((2, 2), 1, dtype=np.uint16))
    arr.set_chunk_now((3, 3), np.full((2, 2), 2, dtype=np.uint16))
    expected = _data(arr)

    arr2 = make_sharded(open_zarr(s, "arr"), (4, 4))
    # Two shards: (0,0) with one chunk, (1,1) with one chunk
    assert _keys(s) == ["arr/c/0/0", "arr/c/1/1"]
    assert np.array_equal(_data(arr2), expected)

    arr3 = make_unsharded(arr2)
    assert _keys(s) == ["arr/c/0/0", "arr/c/3/3"]
    assert np.array_equal(_data(arr3), expected)


def test_make_sharded_int_shard_shape():
    s = MemoryStore()
    _arr, expected = _make_test_array(s, shape=(8, 6, 4), chunk_shape=(2, 2, 2))
    arr2 = make_sharded(open_zarr(s, "arr"), 4)
    assert arr2.shard_shape == (4, 4, 4)
    assert arr2.chunk_shape == (2, 2, 2)
    assert np.array_equal(_data(arr2), expected)
    arr3 = make_unsharded(arr2)
    assert np.array_equal(_data(arr3), expected)


def test_make_sharded_dot_separator():
    s = MemoryStore()
    _arr, expected = _make_test_array(s, sep=".")
    arr2 = make_sharded(open_zarr(s, "arr"), (4, 4))
    assert arr2.is_sharded
    assert _keys(s) == ["arr/c.0.0", "arr/c.0.1", "arr/c.1.0", "arr/c.1.1"]
    assert np.array_equal(_data(arr2), expected)
    arr3 = make_unsharded(arr2)
    assert not arr3.is_sharded
    assert "arr/c.3.3" not in _keys(s)
    assert len(_keys(s)) == 15
    assert np.array_equal(_data(arr3), expected)


def test_make_sharded_idempotent():
    s = MemoryStore()
    _arr, expected = _make_test_array(s)

    arr2 = make_sharded(open_zarr(s, "arr"), (4, 4))
    keys_after_first = _keys(s)
    # Sharding an already-sharded array is a no-op
    arr3 = make_sharded(arr2, (4, 4))
    assert arr3.is_sharded
    assert _keys(s) == keys_after_first
    assert np.array_equal(_data(arr3), expected)

    arr4 = make_unsharded(arr3)
    keys_after_unshard = _keys(s)
    # Unsharding an unsharded array is a no-op
    arr5 = make_unsharded(arr4)
    assert not arr5.is_sharded
    assert _keys(s) == keys_after_unshard
    assert np.array_equal(_data(arr5), expected)


def test_make_sharded_invalid_shard_shape():
    s = MemoryStore()
    _make_test_array(s)
    arr = open_zarr(s, "arr")
    # Not a multiple of the chunk shape
    with pytest.raises(ValueError):
        make_sharded(arr, (3, 4))
    # Wrong number of dimensions
    with pytest.raises(ValueError):
        make_sharded(arr, (4, 4, 4))
    # Not positive
    with pytest.raises(ValueError):
        make_sharded(arr, (0, 4))
    # Nothing was changed
    assert not arr.is_sharded
    assert len(_keys(s)) == 15


def test_make_sharded_needs_writable_store():
    class ReadOnlyStore(ReadableStore):
        def __init__(self, store):
            self._store = store

        def _get(self, key):
            return self._store.get(key)

    s = MemoryStore()
    _make_test_array(s)
    arr = open_zarr(ReadOnlyStore(s), "arr")
    with pytest.raises(TypeError):
        make_sharded(arr, (4, 4))
    # For make_unsharded, the array must be sharded first (unsharded is a no-op)
    make_sharded(open_zarr(s, "arr"), (4, 4))
    arr2 = open_zarr(ReadOnlyStore(s), "arr")
    assert arr2.is_sharded
    with pytest.raises(TypeError):
        make_unsharded(arr2)


# %%%%% Groups (pyramids)


def test_shard_unshard_group():
    s = MemoryStore()
    a = np.arange(64, dtype="float32").reshape(8, 8)
    write_ome_zarr_pyramid(
        s, "pyr", "yx", [PyramidData(a)], nlevels=2, chunk_shape=(2, 2), max_memory=0
    )
    # Note: write_ome_zarr_pyramid uses "." as chunk path separator
    g0 = open_zarr(s, "pyr")
    expected = {c._path: _data(c) for c in g0.children}

    g = make_sharded(open_zarr(s, "pyr"), (4, 4))
    assert isinstance(g, ZarrGroup)
    children = {c._path: c for c in g.children}
    assert set(children) == set(expected)
    for path, child in children.items():
        assert isinstance(child, ZarrArray)
        assert child.is_sharded, path
        assert child.shard_shape == (4, 4)
        assert np.array_equal(_data(child), expected[path]), path
    # All chunk keys use the "." separator and there is one key per shard
    assert all("c/" not in k and "c." in k for k in _keys(s, "pyr"))

    g2 = make_unsharded(open_zarr(s, "pyr"))
    for child in g2.children:
        assert isinstance(child, ZarrArray)
        assert not child.is_sharded
        assert np.array_equal(_data(child), expected[child._path]), child._path


def test_shard_unshard_nested_group():
    s = MemoryStore()
    ZarrGroup.create(s, "g")
    ZarrGroup.create(s, "g/sub")
    a1 = ZarrArray.create(s, "g/a1", (8, 8), "uint16", chunk_shape=(2, 2), fill_value=0)
    a2 = ZarrArray.create(
        s, "g/sub/a2", (8, 8), "uint16", chunk_shape=(2, 2), fill_value=0
    )
    rng = np.random.default_rng(1)
    for arr in (a1, a2):
        for i in range(4):
            for j in range(4):
                arr.set_chunk_now((i, j), rng.integers(0, 100, (2, 2), dtype=np.uint16))
    e1, e2 = _data(a1), _data(a2)

    make_sharded(open_zarr(s, "g"), (4, 4))
    b1 = open_zarr(s, "g/a1")
    b2 = open_zarr(s, "g/sub/a2")
    assert b1.is_sharded and b2.is_sharded
    assert np.array_equal(_data(b1), e1)
    assert np.array_equal(_data(b2), e2)
    assert _keys(s, "g") == [
        "g/a1/c/0/0",
        "g/a1/c/0/1",
        "g/a1/c/1/0",
        "g/a1/c/1/1",
        "g/sub/a2/c/0/0",
        "g/sub/a2/c/0/1",
        "g/sub/a2/c/1/0",
        "g/sub/a2/c/1/1",
    ]

    make_unsharded(open_zarr(s, "g"))
    c1 = open_zarr(s, "g/a1")
    c2 = open_zarr(s, "g/sub/a2")
    assert not c1.is_sharded and not c2.is_sharded
    assert np.array_equal(_data(c1), e1)
    assert np.array_equal(_data(c2), e2)


# %%%%% Interop with zarr-python


def test_interop_make_sharded_read_by_zarr_python():
    zarr = pytest.importorskip("zarr")
    from simplezarr import LocalStore

    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "test.zarr")
        store = LocalStore(path)
        _arr, expected = _make_test_array(store)
        make_sharded(open_zarr(store, "arr"), (4, 4))

        za = zarr.open_array(path + "/arr", mode="r")
        assert np.array_equal(za[:], expected)
    finally:
        shutil.rmtree(tmp)


def test_interop_zarr_python_sharded_then_unsharded():
    zarr = pytest.importorskip("zarr")
    from simplezarr import LocalStore

    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "test.zarr")
        data = np.arange(64, dtype="uint16").reshape(8, 8)
        za = zarr.create_array(
            path,
            shape=(8, 8),
            dtype="uint16",
            chunks=(2, 2),
            shards=(4, 4),
            fill_value=0,
        )
        za[:] = data
        # Remove shard (1,1), so all four chunks in it become missing
        store = LocalStore(path)
        store.erase("c/1/1")
        expected = data.copy()
        expected[4:8, 4:8] = 0

        arr = open_zarr(store, "")
        assert arr.is_sharded
        arr2 = make_unsharded(arr)
        assert not arr2.is_sharded
        assert np.array_equal(_data(arr2), expected)

        # zarr-python reads the unsharded array the same
        za2 = zarr.open_array(path, mode="r")
        assert np.array_equal(za2[:], expected)
    finally:
        shutil.rmtree(tmp)
