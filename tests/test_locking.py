import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from simplezarr import MemoryStore, ZarrArray, SlowStore
from simplezarr.sharding import ShardBuffer


def _run_in_threads(func, args_list, max_workers=8):
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(func, args) for args in args_list]
        for f in futs:
            f.result()


def _data(arr):
    return np.asarray(arr[...].get_now())


# %%%%% Unsharded: concurrent partial writes to the same chunk


def test_concurrent_partial_writes_same_chunk():
    # One single chunk; every row write is a partial (read-modify-write) chunk
    # write. Without a lock, concurrent writes would lose updates.
    s = SlowStore(MemoryStore(), base_delay=0.002, delay_variation=0.002)
    arr = ZarrArray.create(s, "arr", (8, 8), "uint16", chunk_shape=(8, 8), fill_value=0)

    def write_row(i):
        arr[i, :].set_now(np.full(8, i + 1, dtype=np.uint16))

    _run_in_threads(write_row, list(range(8)))

    expected = np.repeat(np.arange(1, 9, dtype=np.uint16)[:, None], 8, axis=1)
    assert np.array_equal(_data(arr), expected)


def test_concurrent_partial_writes_different_chunks_still_parallel():
    # Sanity check that writing different chunks concurrently works and
    # does not corrupt anything (unsharded array, one chunk per key)
    s = MemoryStore()
    arr = ZarrArray.create(s, "arr", (8, 8), "uint16", chunk_shape=(2, 2), fill_value=0)

    def write_chunk(index):
        i, j = index
        arr.set_chunk_soon(
            index, np.full((2, 2), i * 4 + j + 1, dtype=np.uint16)
        ).result()

    _run_in_threads(write_chunk, [(i, j) for i in range(4) for j in range(4)])

    expected = np.zeros((8, 8), dtype=np.uint16)
    for i in range(4):
        for j in range(4):
            expected[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2] = i * 4 + j + 1
    assert np.array_equal(_data(arr), expected)


# %%%%% Sharded: concurrent writes to chunks in the same shard


def test_concurrent_set_chunk_soon_same_shard():
    # All 16 chunks live in a single shard, so every set_chunk_now is a
    # read-modify-write of the same store key. Without a lock, chunks would
    # be lost.
    s = SlowStore(MemoryStore(), base_delay=0.002, delay_variation=0.002)
    arr = ZarrArray.create(
        s, "arr", (8, 8), "uint16", chunk_shape=(2, 2), shard_shape=(8, 8), fill_value=0
    )

    def write_chunk(index):
        i, j = index
        arr.set_chunk_soon(
            index, np.full((2, 2), i * 4 + j + 1, dtype=np.uint16)
        ).result()

    _run_in_threads(write_chunk, [(i, j) for i in range(4) for j in range(4)])

    expected = np.zeros((8, 8), dtype=np.uint16)
    for i in range(4):
        for j in range(4):
            expected[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2] = i * 4 + j + 1
    assert np.array_equal(_data(arr), expected)


def test_shard_buffer_add_from_multiple_threads():
    s = SlowStore(MemoryStore(), base_delay=0.001, delay_variation=0.001)
    arr = ZarrArray.create(
        s, "arr", (8, 8), "uint16", chunk_shape=(2, 2), shard_shape=(4, 4), fill_value=0
    )
    buf = ShardBuffer(arr)

    def add_chunk(index):
        i, j = index
        buf.add_chunk(index, np.full((2, 2), i * 4 + j + 1, dtype=np.uint16))

    _run_in_threads(add_chunk, [(i, j) for i in range(4) for j in range(4)])
    buf.flush_now()

    expected = np.zeros((8, 8), dtype=np.uint16)
    for i in range(4):
        for j in range(4):
            expected[i * 2 : i * 2 + 2, j * 2 : j * 2 + 2] = i * 4 + j + 1
    assert np.array_equal(_data(arr), expected)


def test_set_chunk_now_concurrent_with_buffer_flush():
    # A ShardBuffer flush merges into the existing shard on disk; a
    # concurrent set_chunk_now on another chunk of the same shard must not
    # be lost (and vice versa).
    s = SlowStore(MemoryStore(), base_delay=0.003, delay_variation=0.003)
    arr = ZarrArray.create(
        s, "arr", (4, 4), "uint16", chunk_shape=(2, 2), shard_shape=(4, 4), fill_value=0
    )
    arr.set_chunk_now((0, 0), np.full((2, 2), 1, dtype=np.uint16))

    buf = ShardBuffer(arr)
    buf.add_chunk((1, 0), np.full((2, 2), 2, dtype=np.uint16))

    stop = threading.Event()

    def hammer():
        while not stop.is_set():
            arr.set_chunk_now((1, 1), np.full((2, 2), 3, dtype=np.uint16))

    t = threading.Thread(target=hammer)
    t.start()
    try:
        buf.flush_soon().result()
    finally:
        stop.set()
        t.join()

    got = _data(arr)
    assert np.all(got[0:2, 0:2] == 1)
    assert np.all(got[2:4, 0:2] == 2)
    assert np.all(got[2:4, 2:4] == 3)


# %%%%% The public write_lock() API


def test_write_lock_public_api_and_cleanup():
    s = MemoryStore()
    arr = ZarrArray.create(
        s, "arr", (8, 8), "uint16", chunk_shape=(2, 2), shard_shape=(4, 4), fill_value=0
    )

    # For a sharded array, write_lock() locks the shard's key
    with arr.write_lock((0, 0)):
        assert list(arr._key_locks) == ["arr/c/0/0"]
        data = arr.get_chunk_now((0, 0))
        data[:] = 5
        # Re-entering the same key lock (set_chunk_now locks it internally)
        # must not deadlock, because the key lock is an RLock
        arr.set_chunk_now((0, 0), data)

    assert np.all(arr.get_chunk_now((0, 0)) == 5)
    # The lock registry is cleaned up when no lock is in use anymore
    assert arr._key_locks == {}

    # For an unsharded array, write_lock() locks the chunk's own key
    arr2 = ZarrArray.create(s, "b", (4, 4), "uint16", chunk_shape=(2, 2), fill_value=0)
    with arr2.write_lock((1, 1)):
        assert list(arr2._key_locks) == ["b/c/1/1"]
        data = arr2.get_chunk_now((1, 1))
        data[:] = 7
        arr2.set_chunk_now((1, 1), data)
    assert np.all(arr2.get_chunk_now((1, 1)) == 7)
    assert arr2._key_locks == {}


def test_write_lock_serializes_read_modify_write():
    # Two threads doing a read-modify-write of the same chunk under
    # write_lock(): both increments must be visible in the end.
    s = SlowStore(MemoryStore(), base_delay=0.002, delay_variation=0.002)
    arr = ZarrArray.create(s, "arr", (4, 4), "uint16", chunk_shape=(4, 4), fill_value=0)

    def increment(_):
        with arr.write_lock((0, 0)):
            data = arr.get_chunk_now((0, 0)).copy()
            data[0, 0] += 1
            arr.set_chunk_now((0, 0), data)

    _run_in_threads(increment, [None] * 10)
    assert arr.get_chunk_now((0, 0))[0, 0] == 10
