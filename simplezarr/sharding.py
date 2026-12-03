"""
The logic for the ``sharding_indexed`` codec (Zarr v3).

References:
#
# * https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html
# * https://zarr.dev/zeps/accepted/ZEP0002.html
#
# Some quotes from the spec:
#
# * Sharding logically splits chunks ("shards") into sub-chunks ("inner chunks") that
#   can be individually compressed and accessed.
# * The index contains the offset and nbytes values for each inner chunk. Empty inner
#   chunks are denoted by setting both offset and nbytes to 2^64 - 1.
# * The index is either placed at the end of the file or at the beginning of the file,
#   as configured by the index_location parameter (default "end").
# * Codecs that produce variable-sized encoded representation, such as compression
#   codecs, MUST NOT be used for index codecs.
#
# Notes from simplezarr devs:
#
# * This module contains the logic for sharding: parsing the configuration,
#   index math, encoding/decoding of the shard index and complete shards, and
#   the ShardBuffer for efficiently writing many chunks. The chunk I/O of
#   the ZarrArray itself is done in nodes.py, using the functions in this module.
# * In the metadata, the array's chunk_grid.chunk_shape is the SHARD shape, and the
#   codec configuration's chunk_shape is the INNER chunk shape.
# * The byte size of the encoded index can be derived from the metadata alone,
#   which allows reading the index without reading the whole shard.
"""

from __future__ import annotations

import itertools
import logging
import threading
from collections import deque
from concurrent.futures import Future

import numpy as np

from .codecs import ArrayType, _encode_with_codecs, decode_bytes, encode_array
from .misc import ZarrFuture, executor


__all__ = [
    "MAX_UINT64",
    "DEFAULT_INDEX_CODECS",
    "Sharding",
    "ShardBuffer",
    "validate_shard_shape",
    "split_chunk_index",
    "assemble_shard",
    "parse_shard",
    "index_encoded_size",
    "build_sharding_codec",
]

logger = logging.getLogger("simplezarr")

# The marker for an inner chunk that is not present in the shard.
MAX_UINT64 = 2**64 - 1

# The default codecs for the shard index: little-endian bytes plus a crc32c
# checksum. This is what the spec recommends, and what zarr-python uses,
# so shards written by either library are interoperable.
DEFAULT_INDEX_CODECS = [
    {"name": "bytes", "configuration": {"endian": "little"}},
    {"name": "crc32c"},
]


class Sharding:
    """A parsed sharding_indexed codec configuration.

    Instances represent the ``configuration`` of a ``sharding_indexed``
    codec in the array metadata. The shard shape itself is not part of
    the configuration (it is the chunk shape of the array), so it must
    be provided separately where needed.
    """

    def __init__(
        self,
        chunk_shape: tuple[int, ...],
        codecs: list[dict],
        index_codecs: list[dict],
        index_location: str = "end",
    ):
        self.chunk_shape = chunk_shape
        self.codecs = codecs
        self.index_codecs = index_codecs
        self.index_location = index_location

    @classmethod
    def from_codec_dict(cls, codec_dict: dict) -> Sharding:
        """Create a Sharding object from the codec dict in the array metadata."""
        if not (
            isinstance(codec_dict, dict)
            and codec_dict.get("name") == "sharding_indexed"
        ):
            raise TypeError(
                f"Sharding.from_codec_dict() needs a dict with name 'sharding_indexed', got {codec_dict!r}"
            )
        config = codec_dict.get("configuration", None)
        if not isinstance(config, dict):
            raise TypeError(
                f"Sharding codec configuration must be a dict, got {config!r}"
            )

        # Inner chunk shape
        chunk_shape = config.get("chunk_shape", None)
        if not (
            isinstance(chunk_shape, (list, tuple))
            and len(chunk_shape) >= 1
            and all(isinstance(i, int) and i > 0 for i in chunk_shape)
        ):
            raise TypeError(
                f"Sharding chunk_shape must be a list of positive ints, got {chunk_shape!r}"
            )
        chunk_shape = tuple(int(i) for i in chunk_shape)

        # Inner codecs
        codecs = config.get("codecs", None)
        if not _is_codec_list(codecs):
            raise TypeError(
                f"Sharding codecs must be a list of dicts with at least a field 'name', got {codecs!r}"
            )

        # Index codecs
        index_codecs = config.get("index_codecs", None)
        if not _is_codec_list(index_codecs):
            raise TypeError(
                f"Sharding index_codecs must be a list of dicts with at least a field 'name', got {index_codecs!r}"
            )

        # Index location
        index_location = config.get("index_location", "end")
        if index_location not in ("start", "end"):
            raise TypeError(
                f"Sharding index_location must be 'start' or 'end', got {index_location!r}"
            )

        return cls(chunk_shape, codecs, index_codecs, index_location)


def _is_codec_list(codecs) -> bool:
    return (
        isinstance(codecs, (list, tuple))
        and len(codecs) >= 1
        and all(isinstance(d, dict) and "name" in d for d in codecs)
    )


def validate_shard_shape(
    shard_shape: tuple[int, ...], chunk_shape: tuple[int, ...]
) -> tuple[int, ...]:
    """Check that the shard shape is compatible with the inner chunk shape.

    Per the spec, the inner chunk shape must have the same number of dimensions
    as the shard shape, and must evenly divide it along each dimension.

    Returns the shape of the grid of inner chunks in a shard
    (i.e. the chunks-per-shard tuple).
    """
    shard_shape = tuple(int(i) for i in shard_shape)
    chunk_shape = tuple(int(i) for i in chunk_shape)
    if len(shard_shape) != len(chunk_shape):
        raise ValueError(
            f"Sharding shard_shape {shard_shape!r} and chunk_shape {chunk_shape!r} must have the same number of dimensions."
        )
    for i, (shard_s, chunk_s) in enumerate(zip(shard_shape, chunk_shape, strict=True)):
        if shard_s <= 0 or shard_s % chunk_s != 0:
            raise ValueError(
                f"Sharding shard_shape {shard_shape!r} must be a positive multiple of chunk_shape {chunk_shape!r} (dimension {i})."
            )
    return tuple(s // c for s, c in zip(shard_shape, chunk_shape, strict=True))


def split_chunk_index(
    chunk_index: tuple[int, ...], chunks_per_shard: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split a global inner-chunk index into a shard index and a local (in-shard) index.

    The chunk grid is expressed in inner chunks. The shard index selects
    the shard, the local index the inner chunk within that shard.
    """
    shard_index = tuple(
        i // cps for i, cps in zip(chunk_index, chunks_per_shard, strict=True)
    )
    local_index = tuple(
        i % cps for i, cps in zip(chunk_index, chunks_per_shard, strict=True)
    )
    return shard_index, local_index


def make_index_array(chunks_per_shard: tuple[int, ...]) -> np.ndarray:
    """Create a shard index array in which all inner chunks are marked as missing.

    The array has shape chunks_per_shard + (2,), dtype uint64, and is filled
    with the missing-chunk marker (2^64 - 1).
    """
    shape = (*tuple(chunks_per_shard), 2)
    return np.full(shape, MAX_UINT64, dtype="<u8")


def decode_index(
    index_bytes: bytes, chunks_per_shard: tuple[int, ...], index_codecs: list[dict]
) -> np.ndarray:
    """Decode the encoded shard index into an array of offsets and nbytes.

    The returned array has shape chunks_per_shard + (2,) and dtype uint64,
    following the spec. Missing inner chunks are marked with 2^64 - 1.
    """
    array_type = ArrayType.create((*tuple(chunks_per_shard), 2), "uint64")
    return decode_bytes(memoryview(index_bytes), index_codecs, array_type)


def encode_index(index_array: np.ndarray, index_codecs: list[dict]) -> memoryview:
    """Encode the shard index array (offsets and nbytes) into bytes."""
    return encode_array(index_array, index_codecs)


def index_encoded_size(
    chunks_per_shard: tuple[int, ...], index_codecs: list[dict]
) -> int:
    """Get the byte size of the encoded shard index, derived from the metadata.

    The index starts as an array of 16 bytes per inner chunk (offset and nbytes),
    which is then encoded using the index codecs. Per the spec, index codecs
    must not be variable-size, so the encoded size can be computed exactly.
    """
    n = 1
    for i in chunks_per_shard:
        n *= i
    size = 16 * n
    for codec_dict in index_codecs:
        name = codec_dict.get("name", "")
        if name == "bytes":
            pass  # Does not change the size
        elif name == "crc32c":
            size += 4  # The checksum is appended
        else:
            raise RuntimeError(
                f"The size of the encoded shard index cannot be determined, because index codec {name!r} may produce a variable-sized encoded representation. Per the Zarr spec, only fixed-size codecs (e.g. 'bytes' and 'crc32c') are allowed as index codecs."
            )
    return size


def is_missing_chunk(index_entry) -> bool:
    """Get whether an index entry (offset, nbytes) marks an inner chunk as missing."""
    return index_entry[0] == MAX_UINT64


def assemble_shard(
    encoded_chunks: dict, sharding: Sharding, chunks_per_shard: tuple[int, ...]
) -> bytes | None:
    """Combine the encoded inner chunks and the shard index into a shard.

    The ``encoded_chunks`` is a dict that maps the local (in-shard) index of
    each inner chunk to its encoded bytes. Inner chunks that are not in the
    dict are marked as missing in the index.

    Returns None if there are no encoded chunks, which means that the
    shard should not be stored at all (this matches zarr-python).

    The inner chunks are placed in C order, followed by the index (or
    preceded, for index_location "start").
    """
    index_array = make_index_array(chunks_per_shard)
    parts = []
    offset = 0
    for local_index in itertools.product(*(range(i) for i in chunks_per_shard)):
        encoded = encoded_chunks.get(local_index, None)
        if encoded is None or len(encoded) == 0:
            continue
        index_array[local_index] = (offset, len(encoded))
        parts.append(encoded)
        offset += len(encoded)

    if not parts:
        return None

    if sharding.index_location == "start":
        # The offsets are relative to the start of the shard, which includes the index
        mask = index_array[..., 0] != MAX_UINT64
        index_array[mask, 0] += index_encoded_size(
            chunks_per_shard, sharding.index_codecs
        )
        parts.insert(0, encode_index(index_array, sharding.index_codecs))
    else:
        parts.append(encode_index(index_array, sharding.index_codecs))

    return b"".join(parts)


def parse_shard(
    shard_bytes: bytes, sharding: Sharding, chunks_per_shard: tuple[int, ...]
) -> dict:
    """Split a shard into the encoded bytes of each present inner chunk.

    Returns a dict that maps the local (in-shard) index of each inner
    chunk to its encoded bytes. Inner chunks that are marked as missing
    are not included.
    """
    index_size = index_encoded_size(chunks_per_shard, sharding.index_codecs)
    if sharding.index_location == "start":
        index_bytes = shard_bytes[:index_size]
    else:
        index_bytes = shard_bytes[len(shard_bytes) - index_size :]
    index_array = decode_index(index_bytes, chunks_per_shard, sharding.index_codecs)

    result = {}
    for local_index in itertools.product(*(range(i) for i in chunks_per_shard)):
        offset, nbytes = index_array[local_index]
        if not is_missing_chunk((offset, nbytes)):
            result[local_index] = bytes(shard_bytes[offset : offset + nbytes])
    return result


def build_sharding_codec(
    chunk_shape: tuple[int, ...],
    codecs: list[dict],
    index_codecs: list[dict] | None = None,
    index_location: str = "end",
) -> dict:
    """Build the codec dict for the array metadata that wraps codecs in sharding.

    The ``codecs`` are the codecs for the inner chunks. The ``index_codecs``
    default to the recommended (and zarr-python compatible) combination of
    little-endian bytes and a crc32c checksum.
    """
    if index_codecs is None:
        index_codecs = DEFAULT_INDEX_CODECS
    return {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [int(i) for i in chunk_shape],
            "codecs": codecs,
            "index_codecs": index_codecs,
            "index_location": index_location,
        },
    }


# %%%%% Buffer for sequential writing


def _write_shard_job(
    array, path, shard_index, encoded_chunks, fill_chunks, merge_with_existing
):
    """Executor job for ``ShardBuffer``: write one shard to the store.

    If ``merge_with_existing`` is True, the buffered chunks are first merged
    with the shard's existing content on disk (if any): the buffered chunks
    take precedence, and fill-value chunks are erased.

    The whole job runs under the shard key's lock, so it cannot race with a
    concurrent ``set_chunk_now()`` on a chunk in the same shard.
    """
    with array._key_lock(path):
        if merge_with_existing:
            try:
                shard_bytes = array._store.get(path)
            except FileNotFoundError:
                shard_bytes = None
            if shard_bytes is not None:
                existing = parse_shard(
                    shard_bytes, array._sharding, array._chunks_per_shard
                )
                for local_index in fill_chunks:
                    existing.pop(local_index, None)
                existing.update(encoded_chunks)
                encoded_chunks = existing

        shard = assemble_shard(encoded_chunks, array._sharding, array._chunks_per_shard)
        if shard is None:
            try:
                array._store.erase(path)
            except FileNotFoundError:
                pass
        else:
            array._store.set(path, shard)

        # Invalidate the cached index, so that subsequent reads are fresh
        array._shard_index_cache.pop(shard_index, None)


def _make_aggregate_future(futures: list[Future]) -> Future:
    """Create a Future that resolves when all given futures are done.

    If any of the given futures has an exception, the aggregate future
    gets the first of those exceptions. Returns an already-resolved
    future if the given list is empty.
    """
    aggregate = ZarrFuture("ShardBuffer flush")
    if not futures:
        aggregate.set_result(None)
        return aggregate

    state = [len(futures)]
    lock = threading.Lock()

    def _on_done(_fut):
        with lock:
            state[0] -= 1
            is_last = state[0] == 0
        if is_last:
            for fut in futures:
                err = fut.exception()
                if err is not None:
                    aggregate.set_exception(err)
                    return
            aggregate.set_result(None)

    for fut in futures:
        fut.add_done_callback(_on_done)

    return aggregate


class ShardBuffer:
    """Buffer to efficiently write many chunks to a sharded ``ZarrArray``.

    In this project it is used in ``write_multiscale.py``.

    Writing a chunk to a sharded array with ``set_chunk_now()`` is a
    read-modify-write of the whole shard. When writing many chunks
    sequentially (e.g. when creating a new array), this class avoids
    that: the chunks are encoded and buffered in memory, per shard, and
    each shard is written to the store in one go when all its chunks are
    buffered.

    Usage::

        buf = ShardBuffer(zarr_array)
        for index in ...:
            buf.add_chunk(index, data)
        buf.flush_now()

    Chunks that are all fill-value are not stored, but are marked as
    "handled" (like ``set_chunk_now()`` with ``check_empty=True``).
    Chunks that are not added at all keep whatever content the shard has
    on disk, if any (a shard is only written when it is complete, or on
    ``flush_soon()`` / ``flush_now()``; in that case existing shard
    content is merged).

    The shard writes are submitted to the executor, so they happen in
    parallel; ``flush_soon()`` submits one job per shard, so multiple
    shards are merged and written in parallel, and returns a Future that
    resolves when all pending writes are done. ``flush_now()`` is the
    blocking variant of the same. ``max_pending_nbytes`` (in bytes of
    encoded shard data, or None for no limit) can be set to wait for
    pending writes when more data is pending than that. Reading chunks
    from the array while writes are pending is not guaranteed to see
    those writes; use ``flush_now()`` first.
    """

    def __init__(self, zarr_array):
        if not getattr(zarr_array, "is_sharded", False):
            raise TypeError(
                f"ShardBuffer needs a sharded ZarrArray (created with a shard_shape), got {zarr_array!r}"
            )
        self._array = zarr_array
        self._lock = threading.Lock()  # guards the buffer dicts below
        self._encoded_chunks = {}  # shard_index -> dict of local_index -> encoded bytes
        self._fill_chunks = {}  # shard_index -> set of local_index (chunks that are fill-value)
        self._chunk_counts = {}  # shard_index -> number of chunks added (stored or fill-value)
        self._pending = deque()  # deque of (future, nbytes) of submitted shard writes
        self.pending_nbytes = 0
        self.max_pending_nbytes = None

    def add_chunk(self, index, data, check_empty=True) -> None:
        """Add a chunk to the buffer, like ``set_chunk_now()``.

        A shard is written to the store as soon as all its chunks are
        added. Chunks of a shard must be added at most once; adding a
        chunk again overwrites the buffered (not yet written) chunk.
        """
        array = self._array

        # Check the index and data (same rules as set_chunk_now)
        ndim = array.ndim
        if not (isinstance(index, tuple) and all(isinstance(i, int) for i in index)):
            raise TypeError(
                f"ShardBuffer.add_chunk() needs index to be a tuple of ints, got {index!r}"
            )
        if len(index) != ndim:
            raise IndexError(
                f"ShardBuffer.add_chunk() needs ndim ({ndim}) indices, got {len(index)}"
            )
        if not all(0 <= index[i] < array._chunk_grid_shape[i] for i in range(ndim)):
            raise IndexError(
                "ShardBuffer.add_chunk() index is not within the chunk grid."
            )
        if not isinstance(data, np.ndarray):
            raise TypeError("A chunk should be a numpy array")
        if not (data.shape == array._chunk_shape and data.dtype == array._dtype):
            raise ValueError(
                f"Chunk must have shape {array._chunk_shape!r} and dtype {array._dtype!r}, but got {data.shape!r} and {data.dtype!r}"
            )

        # Get the shard that this chunk belongs to. The buffer is guarded by
        # a lock, so that add_chunk() can be called from multiple threads.
        with self._lock:
            shard_index, local_index = split_chunk_index(index, array._chunks_per_shard)
            encoded_chunks = self._encoded_chunks.setdefault(shard_index, {})
            fill_chunks = self._fill_chunks.setdefault(shard_index, set())
            self._chunk_counts.setdefault(shard_index, 0)

            # Store the encoded chunk, or mark it as fill-value (not stored)
            if check_empty and np.all(data == array._fill_value):
                encoded_chunks.pop(local_index, None)
                fill_chunks.add(local_index)
            else:
                fill_chunks.discard(local_index)
                codecs, types, _codecs_reversed, _types_reversed = (
                    array._get_codecs_resolved()
                )
                encoded_chunks[local_index] = bytes(
                    _encode_with_codecs(data, codecs, types)
                )

            # Write the shard when all its chunks are added
            self._chunk_counts[shard_index] += 1
            if self._chunk_counts[shard_index] == self._nchunks_in_shard(shard_index):
                self._submit_write(shard_index, merge_with_existing=False)

    def flush_soon(self) -> Future:
        """Start writing the shards that are not complete, and return a Future.

        The buffered chunks are merged with the shard's existing content
        on disk (if any): chunks that were added to the buffer take
        precedence, and fill-value chunks are erased. Each shard is
        submitted to the executor as a single job, so the shards are
        flushed in parallel.

        The returned Future resolves when all this buffer's pending
        shard writes have finished (including writes submitted earlier,
        when shards became complete), holding the first error, if any.
        """
        with self._lock:
            for shard_index in list(self._encoded_chunks.keys()):
                if self._encoded_chunks[shard_index] or self._fill_chunks[shard_index]:
                    self._submit_write(shard_index, merge_with_existing=True)
                else:
                    self._pop_shard(shard_index)

        return _make_aggregate_future([fut for fut, _ in self._pending])

    def flush_now(self) -> None:
        """Write the shards that are not complete, and wait for all writes.

        The buffered chunks are merged with the shard's existing content
        on disk (if any): chunks that were added to the buffer take
        precedence, and fill-value chunks are erased. Then this function
        waits until all submitted shard writes have finished, raising an
        error if any of them failed.
        """
        self.flush_soon().result()

    def _pop_shard(self, shard_index) -> None:
        self._encoded_chunks.pop(shard_index, None)
        self._fill_chunks.pop(shard_index, None)
        self._chunk_counts.pop(shard_index, None)

    def _nchunks_in_shard(self, shard_index) -> int:
        """The number of chunks (in the grid) that the given shard contains.

        For shards at the edge of the array, this can be less than the
        full number of chunks per shard.
        """
        n = 1
        grid_shape = self._array._chunk_grid_shape
        chunks_per_shard = self._array._chunks_per_shard
        for i, shard_i in enumerate(shard_index):
            n *= min(chunks_per_shard[i], grid_shape[i] - shard_i * chunks_per_shard[i])
        return n

    def _submit_write(self, shard_index, merge_with_existing) -> None:
        """Submit the write of one shard to the executor, and pop it from the buffer.

        The whole job (optional merge with the existing shard, assembly, and
        write) runs in the executor, one job per shard, so multiple shards
        are written in parallel. The size of the shard after assembly is not
        yet known, so the buffered bytes are used as an estimate for the
        backpressure.
        """
        array = self._array
        encoded_chunks = self._encoded_chunks.pop(shard_index)
        fill_chunks = self._fill_chunks.pop(shard_index)
        self._chunk_counts.pop(shard_index, None)
        fut = executor.submit(
            _write_shard_job,
            array,
            array._chunk_path(shard_index),
            shard_index,
            encoded_chunks,
            fill_chunks,
            merge_with_existing,
        )
        nbytes = sum(len(encoded) for encoded in encoded_chunks.values())
        self._add_pending(fut, nbytes)

    def _add_pending(self, fut, nbytes) -> None:
        """Register a pending shard write, and apply backpressure if enabled."""
        self._pending.append((fut, nbytes))
        self.pending_nbytes += nbytes
        while (
            self.max_pending_nbytes is not None
            and self.pending_nbytes > self.max_pending_nbytes
            and self._pending
        ):
            fut, nbytes = self._pending.popleft()
            self.pending_nbytes -= nbytes
            fut.result()
