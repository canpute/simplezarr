from __future__ import annotations

import struct
import threading
import zipfile
from pathlib import Path

from .base import ReadableStore, ListableStore
from .local import LocalStore


List = list  # for typing


class _StoreFile:
    """A read-only, seekable file-like object for a key in a store.

    The data is served with ``get_partial_values()``, with a read-ahead
    buffer, so that e.g. ``zipfile`` can efficiently use a zip file that
    lives in a store, without downloading it as a whole.
    """

    def __init__(self, store, key: str, size: int, buffer_size: int = 64 * 1024):
        self._store = store
        self._key = key
        self._size = size
        self._buffer_size = int(buffer_size)
        self._pos = 0
        self._buffer = b""
        self._buffer_start = 0  # the file offset of the first byte in the buffer

    # The file protocol used by zipfile

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    @property
    def closed(self):
        return False

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        if whence == 0:
            pos = offset
        elif whence == 1:
            pos = self._pos + offset
        elif whence == 2:
            pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence value {whence!r}")
        self._pos = min(max(0, pos), self._size)
        return self._pos

    def read(self, size=-1):
        if size is None or size < 0:
            size = self._size - self._pos
        if size == 0 or self._pos >= self._size:
            return b""
        i = self._pos - self._buffer_start
        if not (0 <= i < len(self._buffer)):
            # Refill the buffer at the current position
            data = self._store.get_partial_values(
                [(self._key, self._pos, max(size, self._buffer_size))]
            )[0]
            if not data:
                return b""
            self._buffer = data
            self._buffer_start = self._pos
            i = 0
        result = self._buffer[i : i + size]
        self._pos += len(result)
        return result

    def close(self):
        pass  # There is nothing to close; the store stays as it is

    def flush(self):
        pass


class ZipStore(ReadableStore, ListableStore):
    """Implementation of a readable and listable store, using a zip file.

    The keys are the entry names in the zip file. The zip file can be a local
    file (``ZipStore(path)``), or a key in another store (``ZipStore(store,
    key)``). In the latter case the store must implement ``size()`` (all
    stores in this module do), and the data is read with byte-range requests,
    so that e.g. a zip file on an SFTP server does not need to be downloaded
    as a whole (only its central directory, and the ranges that are read).

    Zip files cannot efficiently be updated in-place, so this store is
    read-only. To produce a zip file, write the zarr to a normal store, and
    then zip it (e.g. with ``zipfile``, or with the ``zip`` command).

    This store uses Python's builtin ``zipfile`` module, and therefore
    supports zip64 (files over 4 GiB, and over 65535 entries).

    Arguments:
        path_or_store : a filesystem path to a zip file, or a store
            (ReadableStore) in which the zip file is stored.
        key : the key of the zip file in the given store.
    """

    def __init__(self, path_or_store, key: str | None = None):
        if isinstance(path_or_store, (str, Path)):
            if key is not None:
                raise TypeError(
                    "ZipStore() takes a path, or a store and a key, not both."
                )
            self._name = str(path_or_store)
            self._zip_path = str(path_or_store)  # local zip file
            self._store = None
            self._key = None
            self._zip = zipfile.ZipFile(path_or_store, mode="r")
        elif isinstance(path_or_store, ReadableStore):
            if key is None:
                raise TypeError("ZipStore() requires a key when a store is given.")
            self._name = key
            if isinstance(path_or_store, LocalStore):
                # A local zip file: open it directly
                zip_path = path_or_store.path.joinpath(*key.split("/"))
                self._zip_path = str(zip_path)
                self._store = None
                self._key = None
                self._zip = zipfile.ZipFile(zip_path, mode="r")
            else:
                # A zip in e.g. a remote store: serve it as a file-like object
                size_method = getattr(path_or_store, "size", None)
                if not callable(size_method):
                    raise TypeError(
                        f"ZipStore() requires a store that implements size() "
                        f"(needed to determine the size of the zip file), "
                        f"got {path_or_store!r}"
                    )
                size = size_method(key)
                self._zip_path = None
                self._store = path_or_store
                self._key = key
                self._zip = zipfile.ZipFile(
                    _StoreFile(path_or_store, key, size), mode="r"
                )
        else:
            raise TypeError(
                f"ZipStore() expected a path, or a store and a key, got {path_or_store!r}"
            )

        # The entry names and their info. Directory entries are ignored,
        # since keys never end with a '/'.
        self._entries = {
            info.filename: info for info in self._zip.infolist() if not info.is_dir()
        }
        # Cache of entry name -> absolute offset of the entry's data in the
        # zip file, for stored (uncompressed) entries (see _stored_data_start)
        self._data_start_cache = {}

    def __repr__(self):
        return (
            f"<{self.__class__.__name__} '{self._name}' "
            f"with {len(self._entries)} entries at {hex(id(self))}>"
        )

    def close(self):
        """Close the underlying zip file."""
        self._zip.close()

    def _read_zip_file_ranges(self, ranges: list) -> list[bytes]:
        """Read (start, length) ranges from the zip file itself.

        For a local zip file the file is read directly; for a zip in another
        store, byte-range requests are used (pipelined where the store
        supports it), so the zip does not need to be downloaded as a whole.
        """
        if self._store is not None:
            return self._store.get_partial_values(
                [(self._key, start, length) for start, length in ranges]
            )
        result = []
        with open(self._zip_path, "rb") as f:
            for start, length in ranges:
                f.seek(start)
                result.append(f.read(length))
        return result

    def _stored_data_start(self, info) -> int | None:
        """Get the absolute offset in the zip file where the entry's data starts.

        Only for stored (uncompressed, unencrypted) entries: their data is
        the raw bytes in the zip file, so ranges can be read directly from
        the zip file, without going through ``zipfile`` (which would re-read
        the local file header on every open). Returns None for other entries.
        """
        if info.compress_type != zipfile.ZIP_STORED or (info.flag_bits & 0x1):
            return None
        cached = self._data_start_cache.get(info.filename, None)
        if cached is not None:
            return cached
        # Parse the local file header (30 fixed bytes + filename + extra)
        header = self._read_zip_file_ranges([(info.header_offset, 30)])[0]
        if len(header) < 30 or header[:4] != b"PK\x03\x04":
            return None
        fname_len, extra_len = struct.unpack("<2H", header[26:30])
        data_start = info.header_offset + 30 + fname_len + extra_len
        self._data_start_cache[info.filename] = data_start
        return data_start

    def _get(self, key: str) -> bytes:
        try:
            info = self._entries[key]
        except KeyError:
            raise FileNotFoundError(f"get(): key {key!r} does not exist.") from None
        data_start = self._stored_data_start(info)
        if data_start is not None:
            # Stored entry: read the whole entry as one range of the zip file
            return self._read_zip_file_ranges([(data_start, info.file_size)])[0]
        return self._zip.read(info)

    def _get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        # Group the ranges by key, so that each zip entry is opened only once
        indices_by_key = {}
        for i, (key, _start, _length) in enumerate(key_ranges):
            indices_by_key.setdefault(key, []).append(i)
        result = [None] * len(key_ranges)
        for key, indices in indices_by_key.items():
            try:
                info = self._entries[key]
            except KeyError:
                raise FileNotFoundError(
                    f"Key {key!r} does not exist (for getting partial value)."
                ) from None
            data_start = self._stored_data_start(info)
            if data_start is not None:
                # Stored entry: read the ranges directly from the zip file,
                # at the entry's data offset (no need to open the entry)
                abs_ranges = []
                for i in indices:
                    _key, start, length = key_ranges[i]
                    if start < 0:
                        start += info.file_size
                    if length is None:
                        length = info.file_size - start
                    abs_ranges.append((data_start + start, length))
                values = self._read_zip_file_ranges(abs_ranges)
                for i, value in zip(indices, values, strict=True):
                    result[i] = value
                continue
            with self._zip.open(info) as f:
                for i in indices:
                    _key, start, length = key_ranges[i]
                    if start < 0:
                        start += info.file_size
                    f.seek(start)
                    result[i] = f.read(length)
        return result

    def _list(self) -> list[str]:
        return sorted(self._entries.keys())


class ZipDirStore(ReadableStore, ListableStore):
    """A store that wraps another store, and presents zip files as directories.

    In the wrapped store, a file that ends in ``.zip`` is presented as a
    directory with. The keys below it are the entry names of the zip file,
    so that e.g. a directory with zipped zarr files looks like a directory
    with plain zarr files::

        store = ZipDirStore(LocalStore("my_data"))
        group = open_zarr(store, "dataset.ome.zarr.zip")

    Zip files that contain the data in a root folder named like the original
    directory (i.e. entries like "dataset.ome.zarr/zarr.json") and zips
    without such a root folder are both supported. Other files/directories
    are passed through unchanged, so plain and zipped data can be mixed.

    The zip files are opened lazily. When the wrapped store is not a
    local store, they are read with byte-range requests (see ZipStore),
    so remote zip files are not downloaded as a whole.

    Arguments:
        store : the store that contains the zip files (ReadableStore and ListableStore).
        extension : the file-extension that marks zip files (default ".zip").
    """

    def __init__(self, store: ReadableStore, *, extension: str = ".zip"):
        if not isinstance(store, ListableStore):
            raise TypeError(f"ZipDirStore() requires a listable store, got {store!r}")
        self._sub = store
        self._extension = extension
        self._lock = threading.Lock()
        self._zips = {}  # zip key → ZipStore, opened lazily
        self._zip_names = {}  # dir prefix → the set of names that are zips

    def __repr__(self):
        return f"<{self.__class__.__name__} of {self._sub!r} at {hex(id(self))}>"

    def close(self):
        """Close the zip files that have been opened (not the wrapped store)."""
        with self._lock:
            zips = self._zips
            self._zips = {}
        for zip_store in zips.values():
            zip_store.close()

    def _zip_names_for(self, prefix: str) -> set:
        # The names of the zip files in the given dir-prefix, cached. The
        # prefix is a key-prefix (i.e. "" or "foo/").
        with self._lock:
            names = self._zip_names.get(prefix, None)
        if names is None:
            names = set()
            for item in self._sub.list_dir(prefix or "/"):
                if not item.endswith("/") and item.endswith(self._extension):
                    names.add(item[len(prefix) :])
            with self._lock:
                self._zip_names[prefix] = names
        return names

    def _get_zip_store(self, prefix: str, name: str) -> ZipStore:
        zip_key = prefix + name
        with self._lock:
            zip_store = self._zips.get(zip_key, None)
            if zip_store is None:
                zip_store = ZipStore(self._sub, zip_key)
                self._zips[zip_key] = zip_store
            return zip_store

    def _resolve(self, key: str):
        # Map a key to a zip store (and the entry name in the zip), or None
        # if the key does not refer to content inside a zip file.
        parts = key.split("/")
        for i, part in enumerate(parts):
            if not part.endswith(self._extension):
                continue
            parent = "/".join(parts[:i])
            prefix = f"{parent}/" if parent else ""
            if part in self._zip_names_for(prefix):
                rest = "/".join(parts[i + 1 :])
                return self._get_zip_store(prefix, part), part, rest
        return None, None, key

    def _resolve_dir(self, prefix: str):
        # Like _resolve, but for a directory prefix (ending in "/"), so that
        # listing inside a zip does not require opening other zips.
        parts = [p for p in prefix.split("/") if p]
        for i, part in enumerate(parts):
            if not part.endswith(self._extension):
                continue
            parent = "/".join(parts[:i])
            dir_prefix = f"{parent}/" if parent else ""
            if part in self._zip_names_for(dir_prefix):
                rest = "/".join(parts[i + 1 :])
                return self._get_zip_store(dir_prefix, part), part, rest
        return None, None, prefix

    def _zip_entry(self, zip_store, name, rest) -> str:
        # Get the entry name in the zip for the given rest-path, supporting
        # zips with a root folder named after the zip (the stem).
        stem = name[: -len(self._extension)]
        if rest in zip_store._entries:
            return rest
        if stem and (stem + "/" + rest) in zip_store._entries:
            return stem + "/" + rest
        raise FileNotFoundError(f"Entry {rest!r} does not exist in {name!r}.")

    def _get(self, key: str) -> bytes:
        zip_store, name, rest = self._resolve(key)
        if zip_store is None:
            return self._sub.get(key)
        if not rest:
            raise FileNotFoundError(
                f"get(): key {key!r} does not exist (it is a directory)."
            )
        try:
            return zip_store._get(self._zip_entry(zip_store, name, rest))
        except FileNotFoundError:
            raise FileNotFoundError(f"get(): key {key!r} does not exist.") from None

    def _get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        # Resolve each key to its target (the sub-store, or an entry in a
        # zip), and group the ranges by target, so that each zip entry is
        # opened only once. This keeps partial reads partial: a range read
        # of a key inside a zip does not download the whole zip entry.
        result = [None] * len(key_ranges)
        passthrough = []  # (index, key, start, length)
        zip_groups = {}  # (zip_store, entry) -> list of (index, start, length)
        for i, (key, start, length) in enumerate(key_ranges):
            zip_store, name, rest = self._resolve(key)
            if zip_store is None:
                passthrough.append((i, key, start, length))
                continue
            if not rest:
                raise FileNotFoundError(
                    f"get_partial_values(): key {key!r} does not exist (it is a directory)."
                )
            entry = self._zip_entry(zip_store, name, rest)
            zip_groups.setdefault((zip_store, entry), []).append((i, start, length))

        if passthrough:
            values = self._sub._get_partial_values(
                [(key, start, length) for _i, key, start, length in passthrough]
            )
            for (i, _key, _start, _length), value in zip(
                passthrough, values, strict=True
            ):
                result[i] = value
        for (zip_store, entry), items in zip_groups.items():
            values = zip_store._get_partial_values(
                [(entry, start, length) for _i, start, length in items]
            )
            for (i, _start, _length), value in zip(items, values, strict=True):
                result[i] = value
        return result

    def _list_dir(self, prefix: str) -> list[str]:
        prefix = "" if prefix == "/" else prefix

        # If the prefix is inside a zip file, list within that zip (the zip's
        # central directory is already in memory, so this is cheap)
        zip_store, name, rest = self._resolve_dir(prefix)
        if zip_store is not None:
            stem = name[: -len(self._extension)]
            inner_prefix = rest + "/" if rest else ""
            result = set()
            for entry in zip_store.list():
                # Map the entry to the presented key (strip the root folder
                # named after the stem, if present)
                if stem and entry.startswith(stem + "/"):
                    presented = entry[len(stem) + 1 :]
                else:
                    presented = entry
                if inner_prefix:
                    if not presented.startswith(inner_prefix):
                        continue
                    presented = presented[len(inner_prefix) :]
                first, dash, _rest = presented.partition("/")
                result.add(prefix + inner_prefix + first + dash)
            return sorted(result)

        # Else list the sub-store's directory; present zip files as
        # directories, without opening them
        result = []
        for item in self._sub.list_dir(prefix or "/"):
            if item.endswith("/") or not item.endswith(self._extension):
                result.append(item)
            else:
                result.append(item + "/")
        return sorted(result)

    def _list_prefix(self, prefix: str) -> list[str]:
        prefix = "" if prefix == "/" else prefix

        # If the prefix is inside a zip file, list within that zip
        zip_store, name, rest = self._resolve_dir(prefix)
        if zip_store is not None:
            stem = name[: -len(self._extension)]
            inner_prefix = rest + "/" if rest else ""
            result = []
            for entry in zip_store.list():
                if stem and entry.startswith(stem + "/"):
                    presented = entry[len(stem) + 1 :]
                else:
                    presented = entry
                if presented.startswith(inner_prefix):
                    result.append(prefix + presented)
            return sorted(result)

        # Else: the sub-store's keys, plus the contents of the zips under
        # the prefix (those have to be opened)
        result = []
        for key in self._sub.list_prefix(prefix or "/"):
            if key.endswith(self._extension):
                zprefix, _, zname = key.rpartition("/")
                zprefix += "/" if zprefix else ""
                zip_store = self._get_zip_store(zprefix, zname)
                stem = zname[: -len(self._extension)]
                for entry in zip_store.list():
                    if stem and entry.startswith(stem + "/"):
                        presented = entry[len(stem) + 1 :]
                    else:
                        presented = entry
                    result.append(key + "/" + presented)
            else:
                result.append(key)
        return sorted(result)

    def _list(self) -> list[str]:
        keys = []
        ext = self._extension
        for key in self._sub.list():
            if key.endswith(ext):
                # Present the zip as a directory: its entries are keys
                # under its own name
                prefix, _, name = key.rpartition("/")
                prefix += "/" if prefix else ""
                stem = name[: -len(ext)]
                zip_store = self._get_zip_store(prefix, name)
                for entry in zip_store.list():
                    if entry.startswith(stem + "/"):
                        keys.append(prefix + name + "/" + entry[len(stem) + 1 :])
                    else:
                        keys.append(prefix + name + "/" + entry)
            else:
                keys.append(key)
        return sorted(keys)
