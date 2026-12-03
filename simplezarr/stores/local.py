from __future__ import annotations

from pathlib import Path

from .base import ReadableStore, WritableStore, ListableStore

List = list  # for typing


class MemoryStore(ReadableStore, WritableStore, ListableStore):
    """Implementation of a readable, writable and listable store, based on an in-memory dict."""

    def __init__(self, fields: dict | None = None):
        self._dict = {}
        self._dirs = set()  # keep track of directories
        if fields:
            for k, v in fields.items():
                self.set(k, v)

    @property
    def dict(self):
        """The internal dictionary that contains the data for this store."""
        return self._dict

    @property
    def nbytes(self):
        """The total number of bytes stored in this store."""
        return sum(len(x) for x in self._dict.values())

    def size(self, key: str) -> int:
        """The size (in bytes) of the value at the given key."""
        try:
            return len(self._dict[key])
        except KeyError:
            raise FileNotFoundError(f"size(): key {key!r} does not exist.") from None

    def _get(self, key: str) -> bytes:
        try:
            return self._dict[key]
        except KeyError:
            raise FileNotFoundError(f"get(): key {key!r} does not exist.") from None

    def _set(self, key: str, value: bytes):
        if key in self._dict:
            pass  # overwrite existing key
        else:
            # Make sure no keys exists that we consider 'dirs'
            dir = ""
            for d in key.split("/")[:-1]:
                dir += f"{d}/"
                if dir[:-1] in self._dict:
                    raise NotADirectoryError(
                        f"Cannot set {key!r} because {dir[:-1]!r} exists."
                    )
                self._dirs.add(dir)
            # Make sure no keys exist that consider this key a dir
            if (key + "/") in self._dirs:
                raise IsADirectoryError(
                    f"Cannot set {key!r} because it is a directory."
                )
        if not isinstance(value, bytes):  # only store as bytes
            value = value.tobytes()
        self._dict[key] = value

    def _erase(self, key: str):
        try:
            self._dict.pop(key)
        except KeyError:
            raise FileNotFoundError(f"erase(): key {key!r} does not exist.") from None
        # Note: it would be good to remove from self._dirs for dirs that are now empty. For now we don't bother.

    def _list(self) -> list[str]:
        return sorted(self._dict.keys())


class LocalStore(ReadableStore, WritableStore, ListableStore):
    """Implementation of a readable, writable and listable store, based on the local file system.

    The given path represents the root of the store.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)

    def __repr__(self):
        return f"<LocalStore '{self._path}' at {hex(id(self))}>"

    @property
    def path(self) -> Path:
        """The path on the local filesystem that represents the root of this store."""
        return self._path

    def size(self, key: str) -> int:
        """The size (in bytes) of the value at the given key."""
        p = self._path.joinpath(*key.split("/"))
        if p.is_file():
            return p.stat().st_size
        else:
            raise FileNotFoundError(f"size(): key {key!r} does not exist.")

    def _get(self, key: str) -> bytes:
        p = self._path.joinpath(*key.split("/"))
        if p.is_file():
            return p.read_bytes()
        else:
            raise FileNotFoundError(f"get(): key {key!r} does not exist.")

    def _get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        result = []
        for key, start, length in key_ranges:
            p = self._path.joinpath(*key.split("/"))
            if not p.is_file():
                raise FileNotFoundError(
                    f"Key {key!r} does not exist (for getting partial value)."
                )
            with p.open("rb") as f:
                if start < 0:
                    f.seek(0, 2)
                    start += f.tell()
                f.seek(start)
                result.append(f.read(length))
        return result

    def _set(self, key: str, value: bytes):
        p = self._path.joinpath(*key.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, memoryview) and not value.c_contiguous:
            value = value.tobytes()
        p.write_bytes(value)

    def _set_partial_values(self, key_start_values: List[tuple[str, int, bytes]]):
        for key, start, value in key_start_values:
            p = self._path.joinpath(*key.split("/"))
            if not p.is_file():
                raise FileNotFoundError(
                    f"Key {key!r} does not exist (for setting partial value)."
                )
            if isinstance(value, memoryview) and not value.c_contiguous:
                value = value.tobytes()
            with p.open("r+b") as f:
                f.seek(start)
                f.write(value)

    def _erase(self, key: str):
        p = self._path.joinpath(*key.split("/"))
        if p.is_file():
            p.unlink()
        else:
            raise FileNotFoundError(f"erase(): key {key!r} does not exist.")

    # def _erase_values(self, keys: List[str]):  ->  use default implementation
    # def _erase_prefix(self, prefix: str):  ->  use default implementation, could use shutil.rmtree if we want to optimize this

    def _list(self) -> list[str]:
        return sorted(
            [
                p.relative_to(self._path).as_posix()
                for p in self._path.rglob("*")
                if p.is_file()
            ]
        )

    def _list_prefix(self, prefix: str) -> list[str]:
        d = self._path.joinpath(*prefix.split("/"))
        return sorted(
            [p.relative_to(self._path).as_posix() for p in d.rglob("*") if p.is_file()]
        )

    def _list_dir(self, prefix: str) -> list[str]:
        d = self._path.joinpath(*prefix.split("/"))
        if not d.is_dir():
            return []
        keys = set()
        for p in d.iterdir():
            key = p.relative_to(self._path).as_posix()
            dash = "/" if p.is_dir() else ""
            keys.add(key + dash)
        return sorted(keys)
