"""
Convert zarr arrays between sharded and unsharded, in-place.

The conversion works at the level of the encoded chunk bytes in the store:
the chunk files are packed into shard files (or unpacked from them) as they
are, and then the metadata is adjusted. No chunk is decoded or re-encoded.

Examples:

.. code-block:: python

    from simplezarr import open_zarr
    from simplezarr.utils.shards import make_sharded, make_unsharded

    group = open_zarr(store, "mydata.ome.zarr")
    make_sharded(group, shard_shape=(256, 256, 256))  # every array in the group

    arr = open_zarr(store, "mydata.ome.zarr/level0")
    make_unsharded(arr)
"""

from __future__ import annotations

import copy
import itertools
import json

from .. import sharding
from ..nodes import ZarrArray, ZarrGroup, ZarrNode, join, open_zarr
from ..stores import ListableStore, WritableStore


__all__ = ["make_sharded", "make_unsharded"]


def make_sharded(node: ZarrNode, shard_shape: int | tuple[int, ...]) -> ZarrNode:
    """Convert a zarr array (or every array in a group) to a sharded array, in-place.

    The existing chunk files are packed into shard files (one store key per
    shard, using the ``sharding_indexed`` codec), the old chunk keys are
    removed, and the metadata is updated. The encoded chunk bytes are moved
    as they are; nothing is decoded or re-encoded. Arrays that are already
    sharded are left unchanged.

    Arguments:
        node : ZarrArray or ZarrGroup
            The array to convert, or a group (e.g. a pyramid), in which case
            every array in it (recursively) is converted. Note that the given
            node becomes stale; use the returned node.
        shard_shape : int or tuple[int]
            The shard shape, in elements. An int is used for all dimensions.
            Each dimension must be a multiple of the array's chunk shape.

    Returns:
        The node, re-opened from the store (the given node is stale).
    """
    if isinstance(node, ZarrGroup):
        for child in node.children:
            make_sharded(child, shard_shape)
        return open_zarr(node._store, node._path)
    if not isinstance(node, ZarrArray):
        raise TypeError(f"make_sharded() needs a ZarrArray or ZarrGroup, got {node!r}")
    if node.is_sharded:
        return node  # already sharded: nothing to do

    store = node._store
    if not isinstance(store, WritableStore):
        raise TypeError(f"make_sharded() needs a writable store, got {store!r}")

    chunk_shape = node.chunk_shape
    ndim = node.ndim
    if isinstance(shard_shape, int):
        shard_shape = (shard_shape,) * ndim
    shard_shape = tuple(int(i) for i in shard_shape)
    # Raises ValueError if the shard shape is not a multiple of the chunk shape
    chunks_per_shard = sharding.validate_shard_shape(shard_shape, chunk_shape)

    sharding_config = sharding.Sharding(
        chunk_shape, node._codecs, sharding.DEFAULT_INDEX_CODECS, "end"
    )

    # Group the existing chunk keys by the shard they belong to
    shard_to_keys = {}  # shard_index -> dict of local_index -> chunk key
    for chunk_index, chunk_key in _iter_chunk_keys(store, node, node.chunk_grid_shape):
        shard_index, local_index = sharding.split_chunk_index(
            chunk_index, chunks_per_shard
        )
        shard_to_keys.setdefault(shard_index, {})[local_index] = chunk_key

    # Pack the chunks of each shard into one shard file. Note that shard keys
    # and chunk keys share the same namespace ("c/..."), so the old chunk
    # keys of a shard are erased before its shard key is written (the shard
    # key itself is kept). This is not atomic: if it fails halfway, the
    # array may be inconsistent.
    for shard_index, local_to_key in shard_to_keys.items():
        shard_key = node._chunk_path(shard_index)
        encoded_chunks = {}
        for local_index, chunk_key in local_to_key.items():
            try:
                encoded_chunks[local_index] = store.get(chunk_key)
            except FileNotFoundError:
                pass  # the chunk does not exist; it stays missing in the shard
            if chunk_key != shard_key:
                try:
                    store.erase(chunk_key)
                except FileNotFoundError:
                    pass
        shard_bytes = sharding.assemble_shard(
            encoded_chunks, sharding_config, chunks_per_shard
        )
        if shard_bytes is not None:
            store.set(shard_key, shard_bytes)

    # Update the metadata: the chunk grid gets the shard shape, and the codecs
    # are wrapped in a sharding codec
    metadata = copy.deepcopy(node._metadata)
    metadata["chunk_grid"]["configuration"]["chunk_shape"] = list(shard_shape)
    metadata["codecs"] = [sharding.build_sharding_codec(chunk_shape, node._codecs)]
    store.set(join(node._path, "zarr.json"), json.dumps(metadata, indent=4).encode())

    return open_zarr(store, node._path)


def make_unsharded(node: ZarrNode) -> ZarrNode:
    """Convert a sharded zarr array (or every array in a group) back to unsharded, in-place.

    The shard files are unpacked into chunk files (the encoded chunk bytes are
    moved as they are; nothing is decoded or re-encoded), the shard keys are
    removed, and the metadata is updated. Arrays that are not sharded are
    left unchanged.

    Arguments:
        node : ZarrArray or ZarrGroup
            The array to convert, or a group (e.g. a pyramid), in which case
            every array in it (recursively) is converted. Note that the given
            node becomes stale; use the returned node.

    Returns:
        The node, re-opened from the store (the given node is stale).
    """
    if isinstance(node, ZarrGroup):
        for child in node.children:
            make_unsharded(child)
        return open_zarr(node._store, node._path)
    if not isinstance(node, ZarrArray):
        raise TypeError(
            f"make_unsharded() needs a ZarrArray or ZarrGroup, got {node!r}"
        )
    if not node.is_sharded:
        return node  # not sharded: nothing to do

    store = node._store
    if not isinstance(store, WritableStore):
        raise TypeError(f"make_unsharded() needs a writable store, got {store!r}")

    sharding_config = node._sharding
    chunks_per_shard = node._chunks_per_shard
    chunk_grid_shape = node.chunk_grid_shape
    shard_grid_shape = tuple(
        -(-s // shard_s)
        for s, shard_s in zip(node.shape, node._shard_shape, strict=True)
    )

    # Unpack each shard into chunk files. Note that shard keys and chunk keys
    # share the same namespace ("c/..."), so a chunk key may coincide with a
    # shard key that is not read yet; those chunk keys are written only after
    # all shards are read. This is not atomic: if it fails halfway, the
    # array may be inconsistent.
    shard_entries = list(_iter_chunk_keys(store, node, shard_grid_shape))
    shard_key_set = {key for _, key in shard_entries}
    written_chunk_keys = set()
    deferred = {}  # chunk key -> encoded bytes, for keys that collide with a shard key
    for shard_index, shard_key in shard_entries:
        try:
            shard_bytes = store.get(shard_key)
        except FileNotFoundError:
            continue  # the shard does not exist; all its chunks are missing
        encoded_chunks = sharding.parse_shard(
            shard_bytes, sharding_config, chunks_per_shard
        )
        for local_index, encoded in encoded_chunks.items():
            chunk_index = tuple(
                s * cps + local
                for s, cps, local in zip(
                    shard_index, chunks_per_shard, local_index, strict=True
                )
            )
            if all(chunk_index[i] < chunk_grid_shape[i] for i in range(node.ndim)):
                chunk_key = node._chunk_path(chunk_index)
                if chunk_key in shard_key_set:
                    deferred[chunk_key] = encoded
                else:
                    store.set(chunk_key, encoded)
                    written_chunk_keys.add(chunk_key)
    for chunk_key, encoded in deferred.items():
        store.set(chunk_key, encoded)
        written_chunk_keys.add(chunk_key)

    # Update the metadata: the chunk grid gets the inner chunk shape, and the
    # codecs are the inner codecs of the sharding codec
    metadata = copy.deepcopy(node._metadata)
    metadata["chunk_grid"]["configuration"]["chunk_shape"] = list(node.chunk_shape)
    metadata["codecs"] = sharding_config.codecs
    store.set(join(node._path, "zarr.json"), json.dumps(metadata, indent=4).encode())

    # Remove the shard keys (except those that coincide with a chunk key)
    for _, shard_key in shard_entries:
        if shard_key in written_chunk_keys:
            continue
        try:
            store.erase(shard_key)
        except FileNotFoundError:
            pass

    return open_zarr(store, node._path)


def _iter_chunk_keys(store, node, grid_shape):
    """Iterate over (index, key) of the existing chunk (or shard) keys of the given node.

    Uses the store's listing when available (so that missing keys cost no
    request); otherwise iterates the grid, and the caller must tolerate
    FileNotFoundError when getting the keys.
    """
    chunk_prefix = "c" + node._chunk_path_separator  # e.g. "c/" or "c."
    if isinstance(store, ListableStore):
        dir_prefix = (node._path + "/") if node._path else "/"
        full_prefix = ("" if dir_prefix == "/" else dir_prefix) + chunk_prefix
        for key in store.list_prefix(dir_prefix):
            if key.startswith(full_prefix):
                rest = key[len(full_prefix) :]
                index = tuple(int(p) for p in rest.split(node._chunk_path_separator))
                yield index, key
    else:
        for index in itertools.product(*(range(g) for g in grid_shape)):
            yield index, node._chunk_path(index)
