import json
import os
import shutil
import tempfile

import pytest
import numpy as np

from simplezarr import MemoryStore, ZarrArray
from simplezarr.nodes import open_zarr
from simplezarr.sharding import (
    MAX_UINT64,
    DEFAULT_INDEX_CODECS,
    Sharding,
    assemble_shard,
    build_sharding_codec,
    decode_index,
    encode_index,
    index_encoded_size,
    is_missing_chunk,
    make_index_array,
    parse_shard,
    split_chunk_index,
    validate_shard_shape,
)


# %%%%% Parsing the configuration


def test_sharding_from_codec_dict():
    codec_dict = build_sharding_codec(
        (2, 2), [{"name": "bytes", "configuration": {"endian": "little"}}]
    )
    s = Sharding.from_codec_dict(codec_dict)
    assert s.chunk_shape == (2, 2)
    assert s.codecs == [{"name": "bytes", "configuration": {"endian": "little"}}]
    assert s.index_codecs == DEFAULT_INDEX_CODECS
    assert s.index_location == "end"

    # Explicit index_codecs and index_location
    codec_dict = {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [4, 2],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_location": "start",
        },
    }
    s = Sharding.from_codec_dict(codec_dict)
    assert s.chunk_shape == (4, 2)
    assert s.index_location == "start"


def test_sharding_from_codec_dict_invalid():
    ok_codec_dict = build_sharding_codec(
        (2, 2), [{"name": "bytes", "configuration": {"endian": "little"}}]
    )

    with pytest.raises(TypeError):
        Sharding.from_codec_dict({"name": "bytes"})
    with pytest.raises(TypeError):
        Sharding.from_codec_dict("not a dict")

    for config in [
        {"chunk_shape": 3},  # not a list
        {"chunk_shape": []},  # empty
        {"chunk_shape": [2, 0]},  # zero
        {"chunk_shape": [2, "x"]},  # not an int
        {"chunk_shape": [2, 2], "codecs": []},
        {"chunk_shape": [2, 2], "codecs": "bytes"},
        {"chunk_shape": [2, 2], "index_codecs": []},
        {"chunk_shape": [2, 2], "index_location": "middle"},
    ]:
        codec_dict = {"name": "sharding_indexed", "configuration": config}
        with pytest.raises(TypeError):
            Sharding.from_codec_dict(codec_dict)

    # Missing mandatory fields
    for config in [
        {"codecs": [], "index_codecs": []},
        {"chunk_shape": [2, 2], "index_codecs": []},
        {"chunk_shape": [2, 2], "codecs": []},
    ]:
        with pytest.raises(TypeError):
            Sharding.from_codec_dict(
                {"name": "sharding_indexed", "configuration": config}
            )

    assert ok_codec_dict  # Show that the above did not touch the valid case


# %%%%% Shard shape validation and index math


def test_validate_shard_shape():
    assert validate_shard_shape((4, 4), (2, 2)) == (2, 2)
    assert validate_shard_shape((10, 6), (5, 2)) == (2, 3)
    assert validate_shard_shape((8,), (1,)) == (8,)

    with pytest.raises(ValueError):
        validate_shard_shape((4, 4), (2, 3))  # does not divide
    with pytest.raises(ValueError):
        validate_shard_shape((4, 4), (2,))  # ndim mismatch
    with pytest.raises(ValueError):
        validate_shard_shape((4, 0), (2, 2))  # zero dim


def test_split_chunk_index():
    chunks_per_shard = validate_shard_shape((8, 4), (2, 2))  # (4, 2)
    assert chunks_per_shard == (4, 2)

    assert split_chunk_index((0, 0), (4, 2)) == ((0, 0), (0, 0))
    assert split_chunk_index((3, 1), (4, 2)) == ((0, 0), (3, 1))
    assert split_chunk_index((4, 0), (4, 2)) == ((1, 0), (0, 0))
    assert split_chunk_index((7, 3), (4, 2)) == ((1, 1), (3, 1))


# %%%%% Index encoding / decoding


def test_index_roundtrip():
    for index_codecs in [
        [{"name": "bytes", "configuration": {"endian": "little"}}],
        DEFAULT_INDEX_CODECS,  # bytes + crc32c
    ]:
        chunks_per_shard = (2, 3)
        index_array = make_index_array(chunks_per_shard)
        assert index_array.shape == (2, 3, 2)
        assert index_array.dtype == np.uint64
        assert is_missing_chunk(index_array[1, 2])

        index_array[0, 1] = (16, 34)
        index_array[1, 2] = (50, 34)
        encoded = encode_index(index_array, index_codecs)
        decoded = decode_index(encoded, chunks_per_shard, index_codecs)
        assert np.array_equal(decoded, index_array)


def test_index_encoded_size():
    bytes_le = [{"name": "bytes", "configuration": {"endian": "little"}}]
    assert index_encoded_size((4,), bytes_le) == 16 * 4
    assert index_encoded_size((4, 4), bytes_le) == 16 * 16
    assert index_encoded_size((4, 4, 4), DEFAULT_INDEX_CODECS) == 16 * 64 + 4  # crc32c

    # Variable-size codecs cannot be used for the index
    with pytest.raises(RuntimeError):
        index_encoded_size((4, 4), [{"name": "zstd", "configuration": {}}])
    with pytest.raises(RuntimeError):
        index_encoded_size((4, 4), [*bytes_le, {"name": "gzip", "configuration": {}}])


# %%%%% Shard assembly / parsing


def test_assemble_and_parse_shard():
    sharding = Sharding.from_codec_dict(
        build_sharding_codec(
            (2, 2), [{"name": "bytes", "configuration": {"endian": "little"}}]
        )
    )
    chunks_per_shard = (2, 2)

    # A shard with all chunks present
    encoded_chunks = {
        (0, 0): b"aaaa",
        (0, 1): b"bb",
        (1, 0): b"ccc",
        (1, 1): b"d",
    }
    shard = assemble_shard(encoded_chunks, sharding, chunks_per_shard)
    parsed = parse_shard(shard, sharding, chunks_per_shard)
    assert parsed == encoded_chunks

    # A shard with a missing chunk
    encoded_chunks.pop((0, 1))
    shard = assemble_shard(encoded_chunks, sharding, chunks_per_shard)
    parsed = parse_shard(shard, sharding, chunks_per_shard)
    assert parsed == encoded_chunks

    # An empty shard is not stored at all
    assert assemble_shard({}, sharding, chunks_per_shard) is None


def test_assemble_shard_layout():
    # The index is at the end by default, and the chunks are in C order
    sharding = Sharding.from_codec_dict(
        build_sharding_codec(
            (1, 1), [{"name": "bytes", "configuration": {"endian": "little"}}]
        )
    )
    chunks_per_shard = (2, 2)
    encoded_chunks = {(0, 0): b"a", (0, 1): b"bb", (1, 0): b"ccc", (1, 1): b"dddd"}
    shard = assemble_shard(encoded_chunks, sharding, chunks_per_shard)

    index_array = make_index_array(chunks_per_shard)
    index_array[0, 0] = (0, 1)
    index_array[0, 1] = (1, 2)
    index_array[1, 0] = (3, 3)
    index_array[1, 1] = (6, 4)
    assert shard == b"abbcccdddd" + bytes(
        encode_index(index_array, DEFAULT_INDEX_CODECS)
    )


def test_assemble_and_parse_shard_index_location_start():
    sharding = Sharding(
        (1, 1),
        [{"name": "bytes", "configuration": {"endian": "little"}}],
        [{"name": "bytes", "configuration": {"endian": "little"}}],
        "start",
    )
    chunks_per_shard = (2, 2)
    encoded_chunks = {(0, 0): b"a", (0, 1): b"bb", (1, 1): b"dddd"}
    shard = assemble_shard(encoded_chunks, sharding, chunks_per_shard)

    # Index comes first, offsets are relative to the shard start
    index_array = make_index_array(chunks_per_shard)
    index_size = index_encoded_size(chunks_per_shard, sharding.index_codecs)
    index_array[0, 0] = (index_size, 1)
    index_array[0, 1] = (index_size + 1, 2)
    index_array[1, 1] = (index_size + 3, 4)
    assert shard == bytes(encode_index(index_array, sharding.index_codecs)) + b"abbdddd"

    parsed = parse_shard(shard, sharding, chunks_per_shard)
    assert parsed == encoded_chunks


def test_is_missing_chunk():
    assert is_missing_chunk((MAX_UINT64, MAX_UINT64))
    assert is_missing_chunk((MAX_UINT64, 0))
    assert not is_missing_chunk((0, 16))


# %%%%% Integration with ZarrArray (nodes)


class CountingStore(MemoryStore):
    """A MemoryStore that counts the reads, to check the read behavior of sharding."""

    def __init__(self):
        super().__init__()
        self.get_calls = 0
        self.pgv_calls = 0
        self.pgv_ranges = []

    def get(self, key):
        self.get_calls += 1
        return super().get(key)

    def get_partial_values(self, key_ranges):
        self.pgv_calls += 1
        self.pgv_ranges.extend(key_ranges)
        return super().get_partial_values(key_ranges)


def _make_sharded_array(
    store=None, shape=(8, 8), chunk_shape=(2, 2), shard_shape=(4, 4)
):
    store = store or MemoryStore()
    return store, ZarrArray.create(
        store,
        "arr",
        shape,
        "uint16",
        chunk_shape=chunk_shape,
        shard_shape=shard_shape,
        fill_value=0,
    )


def test_create_sharded_metadata():
    store, arr = _make_sharded_array()

    # Metadata: the chunk grid has the shard shape, the codecs are wrapped
    meta = json.loads(store.get("arr/zarr.json").decode())
    assert meta["chunk_grid"] == {
        "name": "regular",
        "configuration": {"chunk_shape": [4, 4]},
    }
    assert len(meta["codecs"]) == 1
    assert meta["codecs"][0]["name"] == "sharding_indexed"
    config = meta["codecs"][0]["configuration"]
    assert config["chunk_shape"] == [2, 2]
    assert config["index_location"] == "end"
    assert config["index_codecs"] == DEFAULT_INDEX_CODECS
    assert config["codecs"][0]["name"] == "bytes"

    # Parsed properties: chunk_shape is the inner chunk shape
    assert arr.is_sharded
    assert arr.chunk_shape == (2, 2)
    assert arr.chunk_grid_shape == (4, 4)
    assert arr.shard_shape == (4, 4)
    assert arr.shard_grid_shape == (2, 2)


def test_create_sharded_invalid():
    store = MemoryStore()
    with pytest.raises(ValueError):
        # shard_shape ndim mismatch
        ZarrArray.create(
            store, "arr", (8, 8), "uint16", chunk_shape=(2, 2), shard_shape=(4,)
        )
    with pytest.raises(ValueError):
        # shard_shape not a multiple of chunk_shape
        ZarrArray.create(
            store, "arr", (8, 8), "uint16", chunk_shape=(2, 2), shard_shape=(4, 3)
        )
    with pytest.raises(ValueError):
        # shard_shape with a zero dimension
        ZarrArray.create(
            store, "arr", (8, 8), "uint16", chunk_shape=(2, 2), shard_shape=(0, 4)
        )


def test_sharded_roundtrip():
    store, arr = _make_sharded_array()
    data = np.arange(64, dtype="uint16").reshape(8, 8)

    # Write all chunks, one by one. Each write is a read-modify-write of the shard
    for i in range(4):
        for j in range(4):
            arr.set_chunk_now((i, j), data[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2])

    # There are 4 shards, stored as 4 keys
    assert set(store.dict.keys()) == {
        "arr/zarr.json",
        "arr/c/0/0",
        "arr/c/0/1",
        "arr/c/1/0",
        "arr/c/1/1",
    }

    # Read all chunks back
    got = np.concatenate(
        [
            np.concatenate([arr.get_chunk_now((i, j)) for j in range(4)], axis=1)
            for i in range(4)
        ],
        axis=0,
    )
    assert np.array_equal(got, data)

    # And via a slice
    assert np.array_equal(np.asarray(arr[:, :].get_now()), data)

    # Re-open, to also test the metadata parsing of an existing array
    arr2 = open_zarr(store, "arr")
    assert arr2.is_sharded
    assert arr2.shard_shape == (4, 4)
    assert arr2.chunk_shape == (2, 2)
    assert np.array_equal(np.asarray(arr2[2:5, 3:7].get_now()), data[2:5, 3:7])


def test_sharded_fill_value_and_missing():
    store, arr = _make_sharded_array()

    # An absent shard: all chunks are fill-value
    assert np.array_equal(arr.get_chunk_now((1, 1)), np.zeros((2, 2), "uint16"))
    assert arr.get_chunk_now((1, 1), none_if_missing=True) is None

    # A present shard, with a missing chunk
    arr.set_chunk_now((0, 0), np.ones((2, 2), "uint16"))
    assert np.array_equal(arr.get_chunk_now((0, 1)), np.zeros((2, 2), "uint16"))
    assert arr.get_chunk_now((0, 1), none_if_missing=True) is None

    # A non-zero fill value
    store2 = MemoryStore()
    arr2 = ZarrArray.create(
        store2,
        "arr",
        (8, 8),
        "uint16",
        chunk_shape=(2, 2),
        shard_shape=(4, 4),
        fill_value=42,
    )
    assert np.array_equal(arr2.get_chunk_now((0, 0)), np.full((2, 2), 42, "uint16"))

    # A shard from which all chunks are erased is removed from the store
    arr.set_chunk_now((0, 0), np.zeros((2, 2), "uint16"))
    assert "arr/c/0/0" not in store.dict


def test_sharded_overwrite_chunk():
    _, arr = _make_sharded_array()

    # Overwriting a chunk in an existing shard must not affect other chunks
    for i in range(2):
        for j in range(2):
            arr.set_chunk_now((i, j), np.full((2, 2), i * 2 + j, "uint16"))
    arr.set_chunk_now((0, 1), np.full((2, 2), 99, "uint16"))

    assert np.array_equal(arr.get_chunk_now((0, 0)), np.full((2, 2), 0, "uint16"))
    assert np.array_equal(arr.get_chunk_now((0, 1)), np.full((2, 2), 99, "uint16"))
    assert np.array_equal(arr.get_chunk_now((1, 0)), np.full((2, 2), 2, "uint16"))
    assert np.array_equal(arr.get_chunk_now((1, 1)), np.full((2, 2), 3, "uint16"))


def test_sharded_partial_reads_and_index_cache():
    store = CountingStore()
    _, arr = _make_sharded_array(store)
    arr.set_chunk_now((0, 0), np.ones((2, 2), "uint16"))
    arr.set_chunk_now((0, 1), np.full((2, 2), 2, "uint16"))
    store.get_calls = store.pgv_calls = 0
    store.pgv_ranges.clear()

    # The index of a shard is 16 * 4 + 4 (crc32c) = 68 bytes
    index_size = 68

    # Reading a chunk from a cold shard: read the index (as a suffix read,
    # so no size() of the shard is needed), then the chunk
    arr.get_chunk_now((0, 0))
    assert store.pgv_calls == 2  # index + chunk
    assert store.pgv_ranges[0] == ("arr/c/0/0", -index_size, index_size)

    # Reading another chunk from the same (warm) shard: only the chunk itself
    store.pgv_calls = 0
    store.pgv_ranges.clear()
    arr.get_chunk_now((0, 1))
    assert store.pgv_calls == 1

    # Writing a chunk invalidates the cache of that shard
    arr.set_chunk_now((0, 0), np.full((2, 2), 3, "uint16"))
    store.pgv_calls = 0
    store.pgv_ranges.clear()
    arr.get_chunk_now((0, 1))
    assert store.pgv_calls == 2  # index + chunk

    # A missing shard is also cached: the first read tries one suffix read
    # (which fails with FileNotFoundError), after that no more reads happen
    store.pgv_calls = 0
    arr.get_chunk_now((3, 3))
    assert store.pgv_calls == 1
    arr.get_chunk_now((3, 3))
    assert store.pgv_calls == 1


def test_sharded_partial_shards_at_edge():
    # The array shape is not a multiple of the shard shape
    _, arr = _make_sharded_array(shape=(6, 6), chunk_shape=(2, 2), shard_shape=(4, 4))
    data = np.arange(36, dtype="uint16").reshape(6, 6)

    for i in range(3):
        for j in range(3):
            arr.set_chunk_now((i, j), data[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2])
    assert np.array_equal(np.asarray(arr[:, :].get_now()), data)


def test_sharded_index_location_start():
    # Write an array with the index at the start, by crafting the metadata
    store = MemoryStore()
    codec_dict = build_sharding_codec(
        (2, 2),
        [{"name": "bytes", "configuration": {"endian": "little"}}],
        index_codecs=[{"name": "bytes", "configuration": {"endian": "little"}}],
        index_location="start",
    )
    metadata = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [8, 8],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [codec_dict],
    }
    store.set("arr/zarr.json", json.dumps(metadata).encode())

    arr = open_zarr(store, "arr")
    assert arr.is_sharded
    data = np.arange(64, dtype="uint16").reshape(8, 8)
    for i in range(4):
        for j in range(4):
            arr.set_chunk_now((i, j), data[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2])
    assert np.array_equal(np.asarray(arr[:, :].get_now()), data)

    # Parse the shard by hand to verify the layout: index first, then chunks
    shard = store.get("arr/c/0/0")
    cps = (2, 2)
    index_size = index_encoded_size(cps, codec_dict["configuration"]["index_codecs"])
    index_array = decode_index(
        shard[:index_size], cps, codec_dict["configuration"]["index_codecs"]
    )
    assert tuple(index_array[0, 0]) == (
        index_size,
        8,
    )  # first chunk right after the index


def test_sharded_read_does_not_need_size():
    # Reading a shard index uses a suffix read (negative start), so the
    # store's size() method is never needed.
    class NoSizeStore(MemoryStore):
        def size(self, key):
            raise AssertionError("size() should not be called")

    store = NoSizeStore()
    _, arr = _make_sharded_array(store)
    arr.set_chunk_now((0, 0), np.ones((2, 2), "uint16"))
    arr.set_chunk_now((0, 1), np.full((2, 2), 2, "uint16"))

    # Delete the cache so that the index is read again
    arr._shard_index_cache.clear()
    assert np.array_equal(arr.get_chunk_now((0, 0)), np.ones((2, 2), "uint16"))
    assert np.array_equal(arr.get_chunk_now((0, 1)), np.full((2, 2), 2, "uint16"))


def test_sharded_corrupt_shard():
    store, arr = _make_sharded_array()
    # A shard that is smaller than the index
    store.set("arr/c/0/0", b"tooshort")
    with pytest.raises(RuntimeError):
        arr.get_chunk_now((0, 0))


# %%%%% Interop with zarr-python


def test_interop_read_zarr_python():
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

        arr = open_zarr(LocalStore(path))
        assert arr.is_sharded
        assert arr.shard_shape == (4, 4)
        assert arr.chunk_shape == (2, 2)
        assert np.array_equal(np.asarray(arr[:, :].get_now()), data)
    finally:
        shutil.rmtree(tmp)


def test_interop_write_simplezarr():
    zarr = pytest.importorskip("zarr")
    from simplezarr import LocalStore

    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "test.zarr")
        store = LocalStore(path)
        arr = ZarrArray.create(
            store,
            "",
            (8, 8),
            "uint16",
            chunk_shape=(2, 2),
            shard_shape=(4, 4),
            fill_value=0,
        )
        data = np.arange(64, dtype="uint16").reshape(8, 8)
        for i in range(4):
            for j in range(4):
                arr.set_chunk_now((i, j), data[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2])

        za = zarr.open(path, mode="r")
        assert np.array_equal(za[:], data)
    finally:
        shutil.rmtree(tmp)


def test_interop_write_simplezarr_index_start():
    # simplezarr writes index_location "start", zarr-python reads it
    zarr = pytest.importorskip("zarr")
    from simplezarr import LocalStore

    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "test.zarr")
        store = LocalStore(path)
        arr = ZarrArray.create(
            store,
            "",
            (8, 8),
            "uint16",
            chunk_shape=(2, 2),
            shard_shape=(4, 4),
            fill_value=0,
        )
        # Rewrite the metadata with the index at the start
        metadata = json.loads(store.get("zarr.json").decode())
        metadata["codecs"][0]["configuration"]["index_codecs"] = [
            {"name": "bytes", "configuration": {"endian": "little"}}
        ]
        metadata["codecs"][0]["configuration"]["index_location"] = "start"
        store.set("zarr.json", json.dumps(metadata).encode())
        arr = open_zarr(store, "")
        assert arr.is_sharded

        data = np.arange(64, dtype="uint16").reshape(8, 8)
        for i in range(4):
            for j in range(4):
                arr.set_chunk_now((i, j), data[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2])

        za = zarr.open(path, mode="r")
        assert np.array_equal(za[:], data)
    finally:
        shutil.rmtree(tmp)


# %%%%% ShardBuffer


def test_shard_buffer_writes_complete_shards():
    from simplezarr import ShardBuffer

    store = MemoryStore()
    _, arr = _make_sharded_array(store)
    buf = ShardBuffer(arr)

    # Add all chunks of shard (0, 0); it should be written when complete
    data = np.arange(16, dtype="uint16").reshape(4, 4)
    for i in range(2):
        for j in range(2):
            buf.add_chunk((i, j), data[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2])

    buf.flush_now()  # the writes are submitted to the executor, so wait for them
    assert "arr/c/0/0" in store.dict  # written, even though the shard was complete
    got = np.concatenate(
        [
            np.concatenate([arr.get_chunk_now((i, j)) for j in range(2)], axis=1)
            for i in range(2)
        ],
        axis=0,
    )
    assert np.array_equal(got, data)


def test_shard_buffer_flush_partial():
    from simplezarr import ShardBuffer

    store = MemoryStore()
    _, arr = _make_sharded_array(store)
    buf = ShardBuffer(arr)

    # Add only part of a shard, and flush
    buf.add_chunk((0, 0), np.full((2, 2), 1, "uint16"))
    buf.add_chunk((0, 1), np.full((2, 2), 2, "uint16"))
    buf.flush_now()

    # The other chunks of the shard are missing
    assert np.array_equal(arr.get_chunk_now((0, 0)), np.full((2, 2), 1, "uint16"))
    assert np.array_equal(arr.get_chunk_now((0, 1)), np.full((2, 2), 2, "uint16"))
    assert arr.get_chunk_now((1, 0), none_if_missing=True) is None

    # A second round: flush merges with the existing shard content
    buf2 = ShardBuffer(arr)
    buf2.add_chunk((1, 0), np.full((2, 2), 3, "uint16"))
    buf2.flush_now()
    assert np.array_equal(arr.get_chunk_now((0, 0)), np.full((2, 2), 1, "uint16"))
    assert np.array_equal(arr.get_chunk_now((1, 0)), np.full((2, 2), 3, "uint16"))


def test_shard_buffer_fill_value_chunks():
    from simplezarr import ShardBuffer

    store = MemoryStore()
    _, arr = _make_sharded_array(store)
    buf = ShardBuffer(arr)

    # A shard with all fill-value chunks is not written
    buf.add_chunk((0, 0), np.zeros((2, 2), "uint16"))
    buf.add_chunk((0, 1), np.zeros((2, 2), "uint16"))
    buf.add_chunk((1, 0), np.zeros((2, 2), "uint16"))
    buf.add_chunk((1, 1), np.zeros((2, 2), "uint16"))
    buf.flush_now()
    assert "arr/c/0/0" not in store.dict

    # A fill-value chunk erases existing content (via the merge on flush)
    buf2 = ShardBuffer(arr)
    buf2.add_chunk((0, 0), np.full((2, 2), 7, "uint16"))
    buf2.flush_now()
    assert np.array_equal(arr.get_chunk_now((0, 0)), np.full((2, 2), 7, "uint16"))

    buf3 = ShardBuffer(arr)
    buf3.add_chunk((0, 0), np.zeros((2, 2), "uint16"))
    buf3.flush_now()
    assert arr.get_chunk_now((0, 0), none_if_missing=True) is None


def test_shard_buffer_backpressure():
    from simplezarr import ShardBuffer

    store = MemoryStore()
    _, arr = _make_sharded_array(store)
    buf = ShardBuffer(arr)
    buf.max_pending_nbytes = 1  # effectively: wait for each write immediately

    data = np.arange(16, dtype="uint16").reshape(4, 4)
    for i in range(2):
        for j in range(2):
            buf.add_chunk((i, j), data[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2])
        # Shard (0, j) is complete after 2 chunks; its write must be done by now
        if i == 1:
            assert not buf._pending
    buf.flush_now()

    got = np.concatenate(
        [
            np.concatenate([arr.get_chunk_now((i, j)) for j in range(2)], axis=1)
            for i in range(2)
        ],
        axis=0,
    )
    assert np.array_equal(got, data)


def test_shard_buffer_errors():
    from simplezarr import ShardBuffer

    store = MemoryStore()
    _, arr = _make_sharded_array(store)
    buf = ShardBuffer(arr)

    with pytest.raises(TypeError):
        buf.add_chunk(0, np.zeros((2, 2), "uint16"))  # index not a tuple
    with pytest.raises(IndexError):
        buf.add_chunk((0,), np.zeros((2, 2), "uint16"))  # ndim mismatch
    with pytest.raises(IndexError):
        buf.add_chunk((10, 0), np.zeros((2, 2), "uint16"))  # out of the grid
    with pytest.raises(TypeError):
        buf.add_chunk((0, 0), "not an array")
    with pytest.raises(ValueError):
        buf.add_chunk((0, 0), np.zeros((3, 3), "uint16"))  # wrong shape

    # A non-sharded array is not allowed
    arr2 = ZarrArray.create(MemoryStore(), "arr", (8, 8), "uint16", chunk_shape=(2, 2))
    with pytest.raises(TypeError):
        ShardBuffer(arr2)

    # Not a ZarrArray at all
    with pytest.raises(TypeError):
        ShardBuffer("not an array")


def test_shard_buffer_flush_soon():
    from simplezarr import ShardBuffer

    store = MemoryStore()
    _, arr = _make_sharded_array(store)

    # Buffer part of two shards
    buf = ShardBuffer(arr)
    buf.add_chunk((0, 0), np.full((2, 2), 1, "uint16"))  # shard (0, 0)
    buf.add_chunk((3, 3), np.full((2, 2), 2, "uint16"))  # shard (1, 1)

    # flush_soon submits the writes without waiting, and returns a Future
    fut = buf.flush_soon()
    assert not buf._encoded_chunks  # the buffer is emptied
    assert len(buf._pending) == 2  # two shard writes are pending

    # The returned Future resolves when the pending writes are done
    fut.result()
    assert np.array_equal(arr.get_chunk_now((0, 0)), np.full((2, 2), 1, "uint16"))
    assert np.array_equal(arr.get_chunk_now((3, 3)), np.full((2, 2), 2, "uint16"))

    # A second flush_soon (with nothing new) returns an already-resolved Future
    fut2 = buf.flush_soon()
    assert fut2.done() and fut2.exception() is None


def test_shard_buffer_flush_error():
    from simplezarr import ShardBuffer

    class FailingStore(MemoryStore):
        def __init__(self):
            super().__init__()
            self.fail = False

        def set(self, key, value):
            if self.fail:
                raise RuntimeError("write failed")
            return super().set(key, value)

    store = FailingStore()
    _, arr = _make_sharded_array(store)
    buf = ShardBuffer(arr)
    buf.add_chunk((0, 0), np.full((2, 2), 1, "uint16"))
    store.fail = True

    # The error of a failing shard write is propagated via the Future
    fut = buf.flush_soon()
    with pytest.raises(RuntimeError, match="write failed"):
        fut.result()
    with pytest.raises(RuntimeError, match="write failed"):
        buf.flush_now()


def test_shard_buffer_flush_soon_parallel():
    import threading
    from simplezarr import ShardBuffer

    class ParallelProbeStore(MemoryStore):
        """A store whose first n reads must happen concurrently, or fail.

        After the first n reads, all reads pass through. This verifies
        that the flush of multiple shards happens in parallel, without
        making assumptions about reads that may be sequential.
        """

        def __init__(self, n=2, timeout=10):
            super().__init__()
            self._n = n
            self._timeout = timeout
            self._count = 0
            self._done = False
            self._event = threading.Event()
            self._lock = threading.Lock()

        def _get(self, key):
            with self._lock:
                if not self._done:
                    self._count += 1
                    if self._count >= self._n:
                        self._done = True
                        self._event.set()
            if not self._event.wait(self._timeout):
                raise RuntimeError("The shard flushes did not happen in parallel.")
            return super()._get(key)

    store = ParallelProbeStore()
    _, arr = _make_sharded_array(store)

    # Buffer part of two shards; the flush merges them by reading the
    # shards, and both reads must be in flight at the same time
    buf = ShardBuffer(arr)
    buf.add_chunk((0, 0), np.full((2, 2), 1, "uint16"))  # shard (0, 0)
    buf.add_chunk((3, 3), np.full((2, 2), 2, "uint16"))  # shard (1, 1)
    buf.flush_soon()
    buf.flush_now()

    assert np.array_equal(arr.get_chunk_now((0, 0)), np.full((2, 2), 1, "uint16"))
    assert np.array_equal(arr.get_chunk_now((3, 3)), np.full((2, 2), 2, "uint16"))
