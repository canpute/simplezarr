from __future__ import annotations  # Using class names for types without Ruff F821

import json
import math
import threading
from concurrent.futures import Future
from contextlib import contextmanager

import numpy as np

from .codecs import (
    ArrayType,
    _decode_with_codecs,
    _encode_with_codecs,
    resolve_codecs_from_dicts,
)
from .indexing import ChunkGridIndexer, ZarrArraySlice
from .misc import DTYPES, executor, resolve_fill_value
from . import sharding
from .stores import BaseStore, ListableStore, ReadableStore, WritableStore

__all__ = [
    "open_zarr",
    "ZarrNode",
    "ZarrGroup",
    "ZarrArray",
]


def open_zarr(store: ReadableStore, path: str = "") -> ZarrNode:
    """Open a zarr file using the given store and path.

    Zarr files are made up of a tree of nodes. Each node is either a
    ``ZarrGroup`` or a ``ZarrArray``. The arrays are the leaf nodes. When
    opening a Zarr file, it may be a single array, or a group containing
    multiple arrays.

    When the group's zarr.json contains consolidated metadata, the whole
    tree is resolved from that single request, without a store request per node.
    """
    return ZarrNode._from_path(store, path)


def join(*path_parts):
    return "/".join(path_parts).lstrip("/")


class ZarrNode:
    """The base class for ``ZarrGroup`` and ``ZarrArray``.

    A Zarr file is made up of nodes, where arrays are the leaf nodes.
    Each node is represented by a 'directory' and a corresponding 'zarr.json'
    that contains information about the node.
    """

    def __init__(
        self,
        store: ReadableStore | ListableStore | WritableStore,
        path: str,
        metadata: dict | None = None,
        use_consolidated: bool = True,
        *,
        _consolidated: dict | None = None,
    ):
        # Check path
        if not isinstance(path, str):
            raise TypeError(f"{self.__class__.__name__} path must be str, got {path!r}")
        path = path.lstrip("/")
        if path.endswith("/"):
            raise ValueError(
                f"{self.__class__.__name__} path must not end with '/' unless root, got {path!r}"
            )

        self._store = store
        self._path = path
        self._name = self._path.rsplit("/", 1)[-1]

        # The metadata of all descending nodes, as a mapping of relative
        # paths to node metadata, and only set when the zarr.json has
        # consolidated metadata (see utils/consolidate.py). The children
        # can then be resolved without any store request. When
        # ``use_consolidated`` is False, consolidated metadata is ignored
        # (also in descending nodes), e.g. when re-consolidating.
        self._use_consolidated = use_consolidated
        self._consolidated = _consolidated

        assert isinstance(metadata, dict)
        self._metadata = metadata
        self._attributes = {}
        self._parse_metadata()

        self._init_node()

    def __repr__(self):
        return self._one_line_repr()

    @classmethod
    def _from_path(
        cls, store: BaseStore, path: str, *, use_consolidated: bool = True
    ) -> ZarrNode:
        json_text = store.get(join(path, "zarr.json")).decode()
        metadata = json.loads(json_text)

        if metadata["zarr_format"] != 3:  # no-cover
            raise RuntimeError("Assuming Zarr version 3")

        node_type = metadata["node_type"]
        if node_type == "group":
            # Pick up the consolidated metadata (if present), so that the
            # children can be resolved from it without store requests.
            consolidated = (
                _get_consolidated_map(metadata, path) if use_consolidated else None
            )
            return ZarrGroup(
                store,
                path,
                metadata=metadata,
                use_consolidated=use_consolidated,
                _consolidated=consolidated,
            )
        elif node_type == "array":
            return ZarrArray(store, path, metadata=metadata)
        else:  # no-cover
            raise RuntimeError(f"Unexpected node type {node_type!r}")

    @property
    def store(self) -> BaseStore:
        """The store where the data related to this node is stored."""
        return self._store

    @property
    def name(self) -> str:
        """The name of this node, i.e. the part of the path after the last slash."""
        return self._name

    @property
    def path(self) -> str:
        """The full path of this node in the store."""
        return self._path

    @property
    def metadata(self) -> dict:
        """The full metadata for this node, as a Python dictionary."""
        return self._metadata

    @property
    def attributes(self) -> dict:
        """The attributes of this node. I.e. ``metadata["attributes"]``"""
        return self._attributes

    def print_metadata(self):
        """Print a readable representation of the metadata."""
        print(json.dumps(self._metadata, indent=4))

    def _one_line_repr(self):
        raise NotImplementedError()

    def _parse_metadata(self):
        raise NotImplementedError()

    def _init_node(self):
        raise NotImplementedError()


def _get_consolidated_map(metadata: dict, path: str) -> dict | None:
    """Get the consolidated metadata map of a group's metadata, or None if absent.

    The map is a mapping of relative paths to the metadata of the node at
    that path (as written by ``simplezarr.utils.consolidate.consolidate_metadata()``).
    Per the v3 spec, "inline" is the only supported kind (the field is
    reserved for future use); a missing kind or "auto" (written by earlier
    versions of this library) is also accepted. Raises an error for other
    kinds, or if the entry is malformed.
    """
    consolidated = metadata.get("consolidated_metadata", None)
    if consolidated is None:
        return None
    if not (
        isinstance(consolidated, dict)
        and isinstance(consolidated.get("metadata"), dict)
    ):
        raise RuntimeError(
            f"The zarr.json of {path!r} has a malformed 'consolidated_metadata' entry."
        )
    kind = consolidated.get("kind", None)
    if kind not in ("inline", None, "auto"):
        raise RuntimeError(
            f"The zarr.json of {path!r} has consolidated metadata of kind {kind!r}, "
            f"which is not supported (re-consolidate the file to use it)."
        )
    return consolidated["metadata"]


def _children_from_consolidated(store, path: str, consolidated: dict) -> dict:
    """Create the child nodes of a group from a consolidated metadata map.

    No store requests are made; the child groups get their part of the map,
    so their children are resolved from it as well. The map is trusted, but
    malformed entries raise an error (better than silently skipping nodes).
    """
    # Split the (relative-path) keys into first-level entries and sub-maps
    node_meta = {}  # name -> metadata of the node with that name
    sub_maps = {}  # name ->  map for the group with that name
    for key, meta in consolidated.items():
        name, _, rest = key.partition("/")
        if not name or not isinstance(meta, dict):
            raise RuntimeError(
                f"Malformed key {key!r} in the consolidated metadata of {path!r}."
            )
        if rest:
            sub_maps.setdefault(name, {})[rest] = meta
        else:
            if name in node_meta:
                raise RuntimeError(
                    f"Duplicate key {key!r} in the consolidated metadata of {path!r}."
                )
            node_meta[name] = meta

    # Create the nodes
    children = {}
    for name, meta in node_meta.items():
        node_type = meta.get("node_type", None)
        sub_map = sub_maps.pop(name, {})
        if node_type == "group":
            children[name] = ZarrGroup(
                store, join(path, name), metadata=meta, _consolidated=sub_map
            )
        elif node_type == "array":
            if sub_map:
                raise RuntimeError(
                    f"The consolidated metadata of {path!r} lists nodes below "
                    f"the array {name!r}."
                )
            children[name] = ZarrArray(store, join(path, name), metadata=meta)
        else:
            raise RuntimeError(
                f"Unexpected node type {node_type!r} at {join(path, name)!r} in the "
                f"consolidated metadata of {path!r}."
            )

    # Any remaining sub-maps are for nodes that have no entry of their own
    if sub_maps:
        raise RuntimeError(
            f"The consolidated metadata of {path!r} lists nodes below non-existing "
            f"node(s) {','.join(sorted(sub_maps))!r}."
        )

    return children


class ZarrGroup(ZarrNode):
    """The class that represents a group in a Zarr file.

    The ``repr()`` of a group shows its children. One can navigate
    the Zarr file by indexing::

        sub_node = zarr_group['path/to/node']

    """

    @classmethod
    def create(cls, store: WritableStore, path: str, *, attributes: dict | None = None):
        """Create a new ZarrGroup in the given store.

        Arguments:
            store : WritableStore
                The store to write the group to.
            path : str
                The path of the zarr-group in the store.
            attributes : dict
                Additional metadata.
        """
        # Checks
        if not isinstance(path, str):
            raise TypeError(f"ZarrGroup path must be str, got {path!r}")
        if not (attributes is None or isinstance(attributes, dict)):
            raise TypeError(
                f"ZarrGroup attributes must be None or dict, got {attributes!r}"
            )

        # Build metadata
        metadata = {
            "zarr_format": 3,
            "node_type": "group",
        }
        if attributes is not None:
            metadata["attributes"] = attributes

        # Write
        json_text = json.dumps(metadata, indent=4)
        store.set(join(path, "zarr.json"), json_text.encode())

        return cls(store, path, metadata)

    def _parse_metadata(self):
        meta = self._metadata

        # Parse mandatory fields
        assert meta["node_type"] == "group"

        # Parse optional fields
        self._attributes = meta.get("attributes", {})

    def _init_node(self):
        # When we have consolidated metadata, resolve all children from it,
        # so that opening this group costs no further store requests. The
        # consolidated metadata is trusted as-is; re-consolidate after
        # modifying the file (or open via a fresh store) to see the changes.
        if self._consolidated is not None:
            self._children = _children_from_consolidated(
                self._store, self._path, self._consolidated
            )
            return

        # Assume ListableStore
        # todo: use list_dir only lazily

        n = len(self._path)

        items = self._store.list_dir(self._path + "/")

        dir_names = [item[n:].strip("/") for item in items if item.endswith("/")]

        self._children = {}
        for name in dir_names:
            try:
                node = ZarrNode._from_path(
                    self._store,
                    f"{self._path}/{name}",
                    use_consolidated=self._use_consolidated,
                )
            except FileNotFoundError:
                continue  # zarr.json not present, so not a Zarr node
            else:
                self._children[name] = node

    def __repr__(self):
        return self.get_structure(max_depth=1)

    def _one_line_repr(self):
        return f"<{self.__class__.__name__} '{self._path}' with {len(self._children)} children at {hex(id(self))}>"

    @property
    def children(self) -> tuple[ZarrNode]:
        """The child nodes of this group. These can be groups or arrays."""
        return tuple(self._children.values())

    def print_structure(self, max_depth: int = 999):
        """Print the structure of the Zarr file from this group and below."""
        print(self.get_structure(max_depth=max_depth))

    def get_structure(self, max_depth: int = 999, indent: int = 0) -> str:
        """Get the structure of this group as a human-readable string."""
        max_depth = int(max_depth)
        indent = int(indent)

        indent_str = " " * indent
        r = indent_str + self._one_line_repr()
        if self._children and max_depth > 0:
            for child in self.children:
                r += "\n"
                if isinstance(child, ZarrGroup):
                    r += child.get_structure(max_depth - 1, indent + 4)
                else:
                    r += " " * (indent + 4) + child._one_line_repr()
        return r

    def __getitem__(self, path):
        if not isinstance(path, str):
            raise TypeError("ZarrGroup indexing must be done with a str path.")

        name, _, remaining_path = path.rstrip("/").partition("/")

        try:
            ob = self._children[name]
        except KeyError:
            raise KeyError(
                f"ZarrGroup '{self._path}' does not have a child named {name!r}."
            ) from None

        if remaining_path:
            return ob[remaining_path]
        else:
            return ob


class ZarrArray(ZarrNode):
    """The class that represents a Zarr array.

    These arrays don't contain any bytes themselves, but are used as proxies
    that provide metadata about the array. Indexing into a ``ZarrArray`` gives a
    ``ZarrArraySlice`` which can be used to get and set the data as numpy
    arrays.
    """

    @classmethod
    def create(
        cls,
        store: WritableStore,
        path: str,
        shape: tuple[int, ...],
        dtype: str,
        *,
        fill_value: object = None,
        chunk_shape: tuple[int, ...] | None = None,
        shard_shape: tuple[int, ...] | None = None,
        chunk_path_separator: str = "/",
        codecs: list[dict] | None = None,
        dimension_names: list[str] | None = None,
        attributes: dict | None = None,
    ):
        """Create a new ZarrArray in the given store.

        Arguments:
            store : WritableStore
                The store to write the array (json and chunks) to.
            path : str
                The path of the zarr-array in the store.
            shape : tuple[int, ...]
                The shape of the array.
            dtype : str
                The data-type of the array.
            fill_value
                The value to fill in when no chunk is present. The type must match the dtype.
                In most cases None can be provided to mean "zero".
            chunk_shape : tuple[int]
                The shape of the chunks, must match the dimensions of ``shape``.
                If not given or None, there is one chunk with the same shape as the array itself.
            shard_shape : tuple[int]
                The shape of the shards (groups of chunks stored in a single store key),
                using the ``sharding_indexed`` codec. Must match the dimensions of ``shape``,
                and each dimension must be a multiple of the corresponding ``chunk_shape``
                dimension. If not given or None (default), no sharding is used.
            chunk_path_separator : str
                The path-separator to use for chunks. Default '/'. Part of the metadata's ``chunk_key_encoding```.
            codecs : list[dict] | None
                A list of codecs to encode the array data. If None, uses ZSTD compression with level 7,
                using ``{"name": "bytes", "configuration": {"endian": "little"}}``
                and ``{"name": "zstd", "configuration": {"level": 7, "checksum": True}}``.
            dimension_names : tuple[str]
                The names of the dimensions. Optional. The number of names must match the length of the ``shape``.
            attributes : dict
                Additional metadata.
        """

        # Check path
        if not isinstance(path, str):
            raise TypeError(f"ZarrArray path must be str, got {path!r}")

        # Check dtype
        # EXTENSION_POINT: dtype (and fill_value)
        if isinstance(dtype, type) and issubclass(dtype, np.number):
            dtype = dtype.__name__
        elif isinstance(dtype, np.dtype):
            dtype = dtype.name
        elif not isinstance(dtype, str):
            raise TypeError(f"ZarrArray dtype must be str, got {dtype!r}")
        if not (dtype in DTYPES or (dtype.startswith("r") and dtype[1:].isnumeric())):
            # Currently ignoring possible dtypes of extensions
            raise TypeError(f"ZarrArray dtype must be one of {DTYPES}, got {dtype!r}")

        # Check shape
        ndim = len(shape)
        shape = tuple(int(i) for i in shape)
        if ndim < 1:
            raise ValueError(
                f"ZarrArray dimensions must be at least 1D, got shape {shape!r}"
            )
        if any(i <= 0 for i in shape):
            raise ValueError(
                f"ZarrArray dimensions cannot be zero or less, got shape {shape!r}"
            )

        # Check and resolve fill_value
        fill_value = resolve_fill_value(fill_value, dtype)[1]

        # Check and resolve chunk_grid
        # EXTENSION_POINT: chunk_grid
        if chunk_shape is None:
            chunk_shape = shape
        if len(chunk_shape) != ndim:
            raise ValueError(
                f"ZarrArray chunk_shape does not match the shape ndim ({ndim}), got {chunk_shape!r}"
            )
        if any(i <= 0 for i in chunk_shape):
            raise ValueError(
                f"ZarrArray chunk_shape cannot have zero or less dimensions, got {chunk_shape!r}"
            )
        chunk_grid = {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}

        # Check and create chunk_key_encoding
        # EXTENSION_POINT: chunk_key_encoding
        if chunk_path_separator is None:
            chunk_path_separator = "/"
        if not isinstance(chunk_path_separator, str):
            raise TypeError(
                f"ZarrArray chunk_path_separator must be str got {chunk_path_separator!r}"
            )
        chunk_key_encoding = {
            "name": "default",
            "configuration": {"separator": chunk_path_separator},
        }

        # Check and create codecs
        # EXTENSION_POINT: codecs
        if codecs is None:
            codecs = [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "zstd", "configuration": {"level": 7, "checksum": True}},
            ]
        elif not (
            isinstance(codecs, (tuple, list))
            and len(codecs) >= 1
            and all(isinstance(d, dict) and "name" in d for d in codecs)
        ):
            raise ValueError(
                f"ZarrArray codecs must be a list of dicts with at least a field 'name', got {codecs!r}"
            )

        # Check and apply shard_shape, by wrapping the codecs in a sharding codec.
        # The array's chunk grid (in the metadata) then gets the shard shape; the
        # chunk shape becomes part of the sharding codec's configuration.
        if shard_shape is not None:
            shard_shape = tuple(int(i) for i in shard_shape)
            if len(shard_shape) != ndim:
                raise ValueError(
                    f"ZarrArray shard_shape does not match the shape ndim ({ndim}), got {shard_shape!r}"
                )
            sharding.validate_shard_shape(shard_shape, chunk_shape)
            codecs = [sharding.build_sharding_codec(chunk_shape, codecs)]
            chunk_grid = {
                "name": "regular",
                "configuration": {"chunk_shape": shard_shape},
            }

        # Build metadata. The order of the keys matches their order in the spec.
        metadata = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": dtype,
            "chunk_grid": chunk_grid,
            "chunk_key_encoding": chunk_key_encoding,
            "fill_value": fill_value,
            "codecs": codecs,
        }

        if attributes is not None:
            if not isinstance(attributes, dict):
                raise TypeError(
                    f"ZarrGroup attributes must be None or dict, got {attributes!r}"
                )
            metadata["attributes"] = attributes

        # EXTENSION_POINT: storage_transformers
        storage_transformers = []  # Zarr spec 3.1 does not specify any
        if storage_transformers:  # no-cover
            metadata["storage_transformers"] = storage_transformers

        if dimension_names is not None:
            dimension_names = tuple(str(s) for s in dimension_names)
            if len(dimension_names) != ndim:
                raise ValueError(
                    f"ZarrArray dimension_names must match ndim {ndim}, got {dimension_names!r}"
                )
            metadata["dimension_names"] = dimension_names

        # Write
        json_text = json.dumps(metadata, indent=4)
        store.set(join(path, "zarr.json"), json_text.encode())

        return cls(store, path, metadata)

    def _parse_metadata(self):
        meta = self._metadata

        # Parse mandatory fields

        assert meta["node_type"] == "array"

        # Shape
        self._shape = tuple(int(i) for i in meta["shape"])

        # EXTENSION_POINT: dtype (and fill_value)
        self._dtype = dtype = meta["data_type"]
        assert isinstance(dtype, str)
        if not (
            dtype in DTYPES or (dtype.startswith("r") and dtype[1:].isnumeric())
        ):  # no-cover
            raise RuntimeError(f"Zarr dtype extension {dtype!r} is not supported.")
        i = len(dtype)
        while i > 0 and dtype[i - 1].isdigit():
            i -= 1
        self._dtype_bits = int(dtype[i:]) if i < len(dtype) else 8

        # Fill value
        self._fill_value = resolve_fill_value(meta["fill_value"], self._dtype)[0]

        # EXTENSION_POINT: chunk_grid
        self._chunk_grid = meta["chunk_grid"]
        name = self._chunk_grid["name"]
        if name != "regular":  # no-cover
            raise RuntimeError(f"Zarr chunk_grid extension {name!r} is not supported.")
        # For sharded arrays this is the shard shape; it is resolved to the
        # inner chunk shape when the sharding codec is parsed below.
        self._chunk_shape = tuple(self._chunk_grid["configuration"]["chunk_shape"])

        # EXTENSION_POINT: chunk_key_encoding
        self._chunk_key_encoding = meta["chunk_key_encoding"]
        name = self._chunk_key_encoding["name"]
        if name != "default":  # no-cover
            raise RuntimeError(
                f"Zarr chunk_key_encoding extension {name!r} is not supported."
            )
        self._chunk_path_separator = self._chunk_key_encoding["configuration"][
            "separator"
        ]

        # EXTENSION_POINT: codecs
        self._codecs = meta["codecs"]
        assert len(self._codecs) >= 1

        # Detect the sharding codec. If present, the chunk shape in the metadata
        # is the shard shape, and the chunk shape is defined by the codec's
        # configuration. The array's codecs are then the codecs for the inner chunks.
        # EXTENSION_POINT: codecs (sharding)
        sharding_codecs = [
            d
            for d in self._codecs
            if isinstance(d, dict) and d.get("name") == "sharding_indexed"
        ]
        if len(sharding_codecs) > 1:
            raise RuntimeError("Zarr metadata contains multiple sharding codecs.")
        if sharding_codecs:
            if self._codecs[0] is not sharding_codecs[0]:
                raise RuntimeError(
                    "Zarr sharding codec must be the first codec in the metadata."
                )
            if len(self._codecs) > 1:
                raise RuntimeError(
                    "Zarr sharding codec must be the only codec in the metadata."
                )
            self._sharding = sharding.Sharding.from_codec_dict(sharding_codecs[0])
            self._shard_shape = self._chunk_shape
            self._chunks_per_shard = sharding.validate_shard_shape(
                self._shard_shape, self._sharding.chunk_shape
            )
            self._chunk_shape = self._sharding.chunk_shape
            self._codecs = self._sharding.codecs
        else:
            self._sharding = None
            self._shard_shape = None
            self._chunks_per_shard = None

        # The chunk grid shapes, in inner chunks, and in shards if sharded
        self._chunk_grid_shape = tuple(
            math.ceil(array_s / chunk_s)
            for array_s, chunk_s in zip(self._shape, self._chunk_shape, strict=True)
        )
        if self._sharding is not None:
            self._shard_grid_shape = tuple(
                math.ceil(array_s / shard_s)
                for array_s, shard_s in zip(self._shape, self._shard_shape, strict=True)
            )
            self._shard_index_cache = {}  # shard index -> decoded index array
        else:
            self._shard_grid_shape = None

        self._codecs_resolved = None  # resolved and cached when first used

        # Per-store-key locks, to serialize read-modify-write cycles on the
        # same store key across threads (see write_lock()).
        self._key_locks = {}  # key => [RLock, refcount]
        self._key_locks_meta = threading.Lock()

        # Parse optional fields

        self._attributes = meta.get("attributes", {})

        # EXTENSION_POINT: storage_transformers
        self._storage_transformers = meta.get("storage_transformers", [])
        if self._storage_transformers:  # no-cover
            raise RuntimeError(
                "No storage_transformers extensions are currently supported."
            )

        self._dimension_names = meta.get("dimension_names", None)

    def _init_node(self):
        pass

    def _one_line_repr(self):
        shape_str = "x".join(str(i) for i in self.shape)
        return f"<{self.__class__.__name__} '{self._path}' {shape_str} {self.dtype} at {hex(id(self))}>"

    @property
    def dtype(self) -> str:
        """The datatype of the array.

        Possible values include 'bool', 'int8', 'int16', 'int32', 'int64',
        'uint8', 'uint16', 'uint32', 'uint64', 'float16', 'float32', 'float64',
        'complex64', 'complex128', 'rx' (with x a multiple of 8).
        """
        return self._dtype

    @property
    def ndim(self) -> int:
        """The number of dimensions of the array (includes spatial, time, and channel dimensions)."""
        return len(self._shape)

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the array (ndim elements)."""
        return self._shape

    @property
    def size(self) -> int:
        """The size of the array, expressed in number of elements."""
        return int(np.prod(self._shape))

    @property
    def nbytes(self) -> int:
        """The size of the array in bytes (uncompressed)."""
        return int(self.size * self._dtype_bits / 8)

    @property
    def chunk_grid_shape(self) -> tuple[int, ...]:
        """The shape of the chunk grid (ndim elements)."""
        return self._chunk_grid_shape

    @property
    def chunk_shape(self) -> tuple[int, ...]:
        """The shape of each chunk (ndim elements)."""
        return self._chunk_shape

    @property
    def chunk_size(self) -> int:
        """The size of each chunk, in number of elements."""
        return int(np.prod(self._chunk_shape))

    @property
    def chunk_nbytes(self) -> int:
        """The size of each chunk in (uncompressed) bytes."""
        return int(self.chunk_size * self._dtype_bits / 8)

    @property
    def is_sharded(self) -> bool:
        """Whether the array uses the ``sharding_indexed`` codec.

        If True, multiple chunks are stored together in a shard (a single
        store key), and the array has a ``shard_shape`` in addition to
        its (inner) ``chunk_shape``.
        """
        return self._sharding is not None

    @property
    def shard_shape(self) -> tuple[int, ...] | None:
        """The shape of each shard, or None if the array is not sharded."""
        return self._shard_shape

    @property
    def shard_grid_shape(self) -> tuple[int, ...] | None:
        """The shape of the shard grid (ndim elements), or None if the array is not sharded."""
        return self._shard_grid_shape

    @property
    def chunks(self):
        """Select a contiguous set of chunks.

        Similar to ``__getitem__``, but the indices are coordinates in the chunk grid.

        Example::

            arr.chunks[0, 0]  # Select array for the first chunk
            arr.chunks[0, :]  # Select array for first row of chunks
        """
        return ChunkGridIndexer(self)

    def __getitem__(self, selection) -> ZarrArraySlice:
        """Select a slice from the array.

        The returned ``ZarrArraySlice`` can be used to get and set the actual data.

        Examples::

            # The lines below assume ndim=2 for sake of simplicity
            arr[...]  # select the whole array
            arr[0, :]  # select one row
            arr[:10, 100:800:5]  # Slice, optionally with steps
            arr[10, 10]  # select a scalar
        """
        return ZarrArraySlice(self, selection)

    def __setitem__(self, *args):  # co-cover
        raise IndexError(
            "ZarrArray does not support index assignment (``a[..] = foo``), instead use ``a[..].set_now(foo)`` or ``a[..].set_soon(foo)``."
        )

    def _get_codecs_resolved(self) -> tuple:
        """Get the codecs and representation types, resolved and cached.

        The codecs (and the types of their representations) are the same
        for every chunk of this array, so they are resolved and validated
        only once, and the codec instances are shared between chunk
        operations. Returns a 4-tuple with the codecs and types in encoding
        order, followed by the same in reversed (i.e. decoding) order.
        """
        if self._codecs_resolved is None:
            array_type = ArrayType.create(self._chunk_shape, self._dtype)
            codecs, types = resolve_codecs_from_dicts(self._codecs, array_type)
            self._codecs_resolved = (codecs, types, codecs[::-1], types[::-1])
        return self._codecs_resolved

    def get_chunk_now(self, index, none_if_missing=False) -> np.ndarray | None:
        """Read a chunk from the store.

        This function is synchronous; you may want to use ``get_chunk_soon()``
        to do the loading and decompression in a separate thread.

        Converts the index to the path for that chunk, load the bytes
        from the store, and decode them into a numpy array. This
        function is blocking (no threading or async).

        If the chunk does not exist, an array populated with the fill-value is returned,
        unless ``none_if_missing`` is True, in which case None is returned.
        """

        # Check index
        ndim = self.ndim
        if not (isinstance(index, tuple) and all(isinstance(i, int) for i in index)):
            raise TypeError(
                f"ZarrArray.get_chunk_now() needs index to be a tuple of ints, got {index!r}"
            )
        if len(index) != ndim:
            raise IndexError(
                f"ZarrArray.get_chunk_now() needs ndim ({ndim}) indices, got {len(index)}"
            )
        if not all(0 <= index[i] < self._chunk_grid_shape[i] for i in range(ndim)):
            raise IndexError(
                "ZarrArray.get_chunk_now() index is not within the chunk grid."
            )

        # Sharding takes a different path
        if self._sharding is not None:
            return self._get_chunk_now_sharded(index, none_if_missing)

        # Load data. This could take a while if it's a remote/slow store
        path = self._chunk_path(index)
        try:
            encoded_bytes = self._store.get(path)
        except FileNotFoundError:
            encoded_bytes = None

        # Return decoded
        if encoded_bytes is not None:
            _codecs, _types, codecs_reversed, types_reversed = (
                self._get_codecs_resolved()
            )
            return _decode_with_codecs(
                memoryview(encoded_bytes), codecs_reversed, types_reversed
            )
        elif none_if_missing:
            return None
        else:
            return np.full(self._chunk_shape, self._fill_value, self._dtype)

    def _chunk_path(self, index) -> str:
        """Get the store path for the chunk (or shard) with the given index."""
        path = (
            "c"
            + self._chunk_path_separator
            + self._chunk_path_separator.join(f"{x}" for x in index)
        )
        if self._path:
            path = self._path + "/" + path
        return path

    def _get_chunk_now_sharded(self, index, none_if_missing) -> np.ndarray | None:
        """Read a chunk from a shard. Helper function for ``get_chunk_now()``.

        The shard's index is read from the store once (per shard), and cached,
        so that subsequent reads of chunks in the same shard only need to read
        the bytes of that chunk, using partial reads.
        """
        shard_index, local_index = sharding.split_chunk_index(
            index, self._chunks_per_shard
        )
        path = self._chunk_path(shard_index)

        # Get the index for this shard, from the cache, or by reading it from the store
        index_array = self._shard_index_cache.get(shard_index, None)
        if index_array is None:
            index_array = self._load_shard_index(shard_index, path)

        # Get the entry for the requested chunk
        entry = index_array[local_index]
        if sharding.is_missing_chunk(entry):
            if none_if_missing:
                return None
            else:
                return np.full(self._chunk_shape, self._fill_value, self._dtype)
        offset, nbytes = int(entry[0]), int(entry[1])

        # Load the encoded bytes for the chunk
        encoded_bytes = self._store.get_partial_values([(path, offset, nbytes)])[0]

        # Decode the chunk
        _codecs, _types, codecs_reversed, types_reversed = self._get_codecs_resolved()
        return _decode_with_codecs(
            memoryview(encoded_bytes), codecs_reversed, types_reversed
        )

    def _load_shard_index(self, shard_index, path) -> np.ndarray:
        """Read the index of the given shard from the store, and add it to the cache.

        For a shard that does not exist in the store, an index in which all
        chunks are missing is cached.
        """
        index_size = sharding.index_encoded_size(
            self._chunks_per_shard, self._sharding.index_codecs
        )

        # The index is at the start, or (default) at the end of the shard.
        # A negative start reads a suffix of the value, so the size of the
        # shard does not need to be known.
        if self._sharding.index_location == "start":
            key_range = (path, 0, index_size)
        else:
            key_range = (path, -index_size, index_size)

        try:
            index_bytes = self._store.get_partial_values([key_range])[0]
        except FileNotFoundError:
            return self._cache_missing_shard_index(shard_index)
        if len(index_bytes) < index_size:
            raise RuntimeError(
                f"Shard {path!r} is too small to contain a shard index of {index_size} bytes; the shard seems corrupt."
            )

        index_array = sharding.decode_index(
            index_bytes, self._chunks_per_shard, self._sharding.index_codecs
        )
        self._shard_index_cache[shard_index] = index_array
        return index_array

    def _cache_missing_shard_index(self, shard_index) -> np.ndarray:
        """Create and cache an index for a shard that is not in the store."""
        index_array = sharding.make_index_array(self._chunks_per_shard)
        self._shard_index_cache[shard_index] = index_array
        return index_array

    def get_chunk_soon(self, index) -> Future[np.ndarray]:
        """Read a chunk and return a ``concurrent.futures.Future``.

        Calls ``get_chunk_now()`` in a separate thread (using a ``ThreadPoolExecutor``).
        One can wait for the result, and also combine multiple reads in parallel.

        This has little to do with async programming and asyncio, although the future-object
        can be converted to an awaitable using ``asyncio.wrap_future()``.

        Example to wait for the data::

            f = zarr_array.get_chunk_soon(...)
            data = f.result()

        Combine multiple reads in parallel::

            f1 = zarr_array.get_chunk_soon(...)
            f2 = zarr_array.get_chunk_soon(...)
            f3 = zarr_array.get_chunk_soon(...)

            data1, data2, data3 = [f.result() for f in [f1, f2, f3]]

        Asynchronously await the data::

            f = zarr_array.get_chunk_soon(...)
            data = await asyncio.wrap_future(f)

        Async and parallel reads::

            f1 = zarr_array.get_chunk_soon(...)
            f2 = zarr_array.get_chunk_soon(...)
            f3 = zarr_array.get_chunk_soon(...)

            asyncio_futures = [asyncio.wrap_future(f) for f in [f1, f2, f3]]
            data1, data2, data3 = await asyncio.gather(*asyncio_futures)

        """
        return executor.submit(self.get_chunk_now, index)

    def write_lock(self, index: tuple[int, ...]):
        """Context manager that locks the store key of the given chunk index.

        Use this around a read-modify-write cycle on a chunk, so that
        concurrent writes to the same chunk (or, for a sharded array, to the
        same shard) do not lose updates.

        For an unsharded array this locks the chunk's own key; for a sharded
        array it locks the key of the shard that the chunk belongs to.
        Writes to different keys are not blocked by each other.
        """
        return self._key_lock(self._key_for_chunk_index(index))

    def _key_for_chunk_index(self, index: tuple[int, ...]) -> str:
        """The store key that the given chunk index is stored under."""
        if self._sharding is not None:
            index, _local_index = sharding.split_chunk_index(
                index, self._chunks_per_shard
            )
        return self._chunk_path(index)

    @contextmanager
    def _key_lock(self, path: str):
        # the refcount makes sure an entry is only removed when no thread holds or waits
        # for its lock. The lock is an RLock, so a thread that already holds it can
        # re-enter (e.g. when ``set_chunk_now()`` is called while ``write_lock()`` is held).
        with self._key_locks_meta:
            entry = self._key_locks.get(path)
            if entry is None:
                entry = self._key_locks[path] = [threading.RLock(), 0]
            entry[1] += 1
            lock = entry[0]
        try:
            with lock:
                yield
        finally:
            with self._key_locks_meta:
                entry[1] -= 1
                if entry[1] == 0 and self._key_locks.get(path) is entry:
                    del self._key_locks[path]

    def set_chunk_now(self, index, data, check_empty=True) -> None:
        """Write a chunk to the store.

        Converts the index to the path for that chunk. Encodes the array
        to bytes, and save these to the store. This function is blocking
        (no threading or async).
        """

        # Check index
        ndim = self.ndim
        if not (isinstance(index, tuple) and all(isinstance(i, int) for i in index)):
            raise TypeError(
                f"ZarrArray.set_chunk_now() needs index to be a tuple of ints, got {index!r}"
            )
        if len(index) != ndim:
            raise IndexError(f"ZarrArray.set_chunk_now() needs ndim ({ndim}) indices.")
        if not all(0 <= index[i] < self._chunk_grid_shape[i] for i in range(ndim)):
            raise IndexError(
                "ZarrArray.set_chunk_now() index is not within the chunk grid."
            )

        # Check data
        if not isinstance(data, np.ndarray):
            raise TypeError("A chunk should be a numpy array")
        if not (data.shape == self._chunk_shape and data.dtype == self._dtype):
            raise ValueError(
                f"Chunk must have shape {self._chunk_shape!r} and dtype {self._dtype!r}, but got {data.shape!r} and {data.dtype!r}"
            )

        # Sharding takes a different path
        if self._sharding is not None:
            self._set_chunk_now_sharded(index, data, check_empty)
            return

        # Write (or erase) the chunk
        path = self._chunk_path(index)
        if check_empty and np.all(data == self._fill_value):
            try:
                self._store.erase(path)
            except FileNotFoundError:
                pass
        else:
            codecs, types, _codecs_reversed, _types_reversed = (
                self._get_codecs_resolved()
            )
            encoded_bytes = _encode_with_codecs(data, codecs, types)
            self._store.set(path, encoded_bytes)

    def _set_chunk_now_sharded(self, index, data, check_empty) -> None:
        """Write a chunk to a shard. Helper function for ``set_chunk_now()``.

        A shard is stored in a single store key, so writing a chunk means
        reading the whole shard, updating the chunk in it, and writing
        the shard back (a read-modify-write). Writing chunks sequentially
        is more efficient with a ``ShardBuffer``.
        """
        shard_index, local_index = sharding.split_chunk_index(
            index, self._chunks_per_shard
        )
        path = self._chunk_path(shard_index)

        # Lock the shard's key, so that concurrent writes to chunks in the
        # same shard (or a ShardBuffer flush merging into it) do not race
        # on this read-modify-write of the whole shard.
        with self._key_lock(path):
            # Read the current shard, if present
            try:
                shard_bytes = self._store.get(path)
            except FileNotFoundError:
                shard_bytes = None
            if shard_bytes is None:
                encoded_chunks = {}
            else:
                encoded_chunks = sharding.parse_shard(
                    shard_bytes, self._sharding, self._chunks_per_shard
                )

            # Add the encoded chunk (or remove it if it is all fill-value)
            if check_empty and np.all(data == self._fill_value):
                encoded_chunks.pop(local_index, None)
            else:
                codecs, types, _codecs_reversed, _types_reversed = (
                    self._get_codecs_resolved()
                )
                encoded_chunks[local_index] = bytes(
                    _encode_with_codecs(data, codecs, types)
                )

            # Write the shard back (or remove it if it has no chunks left)
            shard = sharding.assemble_shard(
                encoded_chunks, self._sharding, self._chunks_per_shard
            )
            self._shard_index_cache.pop(shard_index, None)
            if shard is None:
                try:
                    self._store.erase(path)
                except FileNotFoundError:
                    pass
            else:
                self._store.set(path, shard)

    def set_chunk_soon(self, index, data) -> Future[None]:
        """Write a chunk and return a ``concurrent.futures.Future``.

        Calls ``set_chunk_now()`` in a separate thread (using a ``ThreadPoolExecutor``).
        One can wait for the result, and also combine multiple writes in parallel.

        This has little to do with async programming and asyncio, although the future-object
        can be converted to an awaitable using ``asyncio.wrap_future()``.

        Example to write and forget::

            f = zarr_array.set_chunk_soon(...)

        Combine multiple writes in parallel, and wait for them to finish::

            f1 = zarr_array.set_chunk_soon(...)
            f2 = zarr_array.set_chunk_soon(...)
            f3 = zarr_array.set_chunk_soon(...)

            [f.result() for f in [f1, f2, f3]]

        Asynchronously await the data::

            f = zarr_array.set_chunk_soon(...)
            await asyncio.wrap_future(f)

        Async and parallel reads::

            f1 = zarr_array.set_chunk_soon(...)
            f2 = zarr_array.set_chunk_soon(...)
            f3 = zarr_array.set_chunk_soon(...)

            asyncio_futures = [asyncio.wrap_future(f) for f in [f1, f2, f3]]
            await asyncio.gather(*asyncio_futures)

        """
        return executor.submit(self.set_chunk_now, index, data)
