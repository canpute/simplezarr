# The store interface and implementations. This code follows the abstract store
# interface as defined in the Zarr spec:
#
#     https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html
#
# Some quotes from the spec, for easy reference:
#
# * The store interface is intended to be simple to implement using a variety of
#   different underlying storage technologies.
# * It is assumed that the store holds (key, value) pairs, with only one such pair
#   for any given key. I.e., a store is a mapping from keys to values.
# * It is also assumed that keys are case sensitive, i.e., the keys “foo” and
#   “FOO” are different.
# * In the context of this interface, a key is a Unicode string, where the final
#   character is not a '/' character.
# * In the context of this interface, a prefix is a string containing only
#   characters that are valid for use in keys and ending with a trailing '/'
#   character.
# * The store operations are grouped into three sets of capabilities: readable,
#   writeable and listable. It is not necessary for a store implementation to
#   support all of these capabilities.
#
# Further, the spec seems to assume that there is no dash prefix; so "a/b", rather
# than "/a/b". We follow this in the stores.
#
# In this implementation we intend to clearly define the exceptions that the store's
# method may raise, as that is a part of the API too. To do so we discern:
#
# - TypeError and ValueError for programmer errors for the improper usage of the API.
# - IOError for anything else, preferably a builtin subclass, see below.
# - FileNotFoundError: key not present in the store. Can be caught and handled!
# - NotADirectoryError: prefix is not present in the store.
# - PermissionError: the data is present but not allowed.
# - ConnectionError: the request could not connect or was aborted.
# - TimeoutError: the request timed out.
#
# Of these, ConnectionError and TimeoutError are considered transient errors: the
# RetryStore wrapper retries them (with an increasing delay) until a total timeout
# is reached, after which it raises a TimeoutError. Downstream code can thus treat
# any error that a store raises as a genuine (non-retryable) error.


from __future__ import annotations

import errno
import posixpath
import queue
import random
import stat
import struct
import threading
import time
import zipfile
from pathlib import Path

try:
    import paramiko
except ImportError:
    paramiko = None

__all__ = [
    "BaseStore",
    "ReadableStore",
    "WritableStore",
    "ListableStore",
    "MemoryStore",
    "LocalStore",
    "SftpStore",
    "ZipStore",
    "ZipDirStore",
    "WrapperStore",
    "SlowStore",
    "RetryStore",
]

List = list  # for typing


def check_key(ob: object, method: str, key: str) -> str:
    if not isinstance(key, str):
        raise TypeError(
            f"{ob.__class__.__name__}.{method}(): key must be a str, got {key!r}"
        )
    if key.startswith("/"):
        raise ValueError(
            f"{ob.__class__.__name__}.{method}(): key must not start with '/', got {key!r}"
        )
    if not key:
        raise ValueError(
            f"{ob.__class__.__name__}.{method}(): key must not be empty, got {key!r}"
        )
    if key.endswith("/"):
        raise ValueError(
            f"{ob.__class__.__name__}.{method}(): key must not end with '/', got {key!r}"
        )
    if any(name.count(".") == len(name) for name in key.split("/")):
        raise ValueError(
            f"{ob.__class__.__name__}.{method}(): prefix parts cannot only consists of period chars, got {key!r}"
        )
    return key


def check_prefix(ob: object, method: str, prefix: str) -> str:
    if not isinstance(prefix, str):
        raise TypeError(
            f"{ob.__class__.__name__}.{method}(): prefix must be a str, got {prefix!r}"
        )
    if prefix != "/" and prefix.startswith("/"):
        raise ValueError(
            f"{ob.__class__.__name__}.{method}(): prefix must not start with '/', got {prefix!r}"
        )
    if not prefix.endswith("/"):
        raise ValueError(
            f"{ob.__class__.__name__}.{method}(): prefix must end with '/', got {prefix!r}"
        )
    if len(prefix) > 1 and any(
        name.count(".") == len(name) for name in prefix[:-1].split("/")
    ):
        raise ValueError(
            f"{ob.__class__.__name__}.{method}(): prefix parts cannot only consists of period chars, got {prefix!r}"
        )
    return prefix


def check_key_range(ob: object, key_range) -> tuple[str, int, int | None]:
    if not (isinstance(key_range, tuple) and len(key_range) == 3):
        raise TypeError(
            f"f{ob.__class__.__name__}.get_partial_values(): key_ranges entries must be 3-element tuples."
        )
    return key_range


def check_key_start_value(ob: object, key_start_value) -> tuple[str, int, bytes]:
    if not (isinstance(key_start_value, tuple) and len(key_start_value) == 3):
        raise TypeError(
            f"f{ob.__class__.__name__}.set_partial_values(): key_start_values entries must be 3-element tuples."
        )
    return key_start_value


class BaseStore:
    """The base store class.

    Zarr data is stored as a set of key-value pairs. This can be a directory with
    files on your hard-drive. Or a Python dict in memory, or a remote resource
    accessible over the internet.

    Stores give access to that data in a consistent way, so that the code that
    reads/writes the Zarr data does not have to care how/where the data is stored.
    Multiple implementations are provided. But also wrapper stores for various
    purposes.
    """

    pass


class ReadableStore(BaseStore):
    """A store that can read keys.

    Partial getting is implemented in this base class by using ``.get()``, and
    then taking a slice.
    """

    def get(self, key: str) -> bytes:
        """Retrieve the value associated with a given key."""
        check_key(self, "get", key)
        return self._get(key)

    def _get(self, key: str) -> bytes:
        raise NotImplementedError()

    def get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        """Retrieve possibly partial values from given key_ranges.

        The ``key_ranges`` is an iterable of (key, range_start, range_length),
        where range_length may be None to indicate the full remaining length.
        A negative range_start counts from the end of the value (like Python
        slicing), so e.g. (key, -100, 100) gets the last 100 bytes, without
        needing to know the size of the value.
        """
        key_ranges2 = []
        for key_range in key_ranges:
            key, start, length = check_key_range(self, key_range)
            check_key(self, "get_partial_values", key)
            start = int(start)
            length = None if length is None else int(length)
            key_ranges2.append((key, start, length))
        return self._get_partial_values(key_ranges2)

    def _get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        # Default implementation, using .get()
        result = []
        for key, i1, length in key_ranges:
            # Negative i1 counts from the end (like slicing); if such a range
            # reaches or passes the end, read to the end of the value.
            if length is None or (i1 < 0 and i1 + length >= 0):
                i2 = None
            else:
                i2 = i1 + length
            full_value = self.get(key)
            result.append(full_value[i1:i2])
        return result


class WritableStore(BaseStore):
    """A store that can write and delete keys.

    Partial setting is implemented in this base class by using ``.get()``,
    updating the value, and then ``.set()``. Similarly, ``erase_values()`` and
    ``erase_prefix()`` are implemented in the base class; they can be overridden
    if a subclass can implement it more efficiently.
    """

    def set(self, key: str, value: bytes) -> None:
        """Store a (key, value) pair."""
        check_key(self, "set", key)
        if not isinstance(value, (bytes, memoryview)):
            raise TypeError("Store data should be bytes or memoryview.")
        return self._set(key, value)

    def _set(self, key: str, value: bytes):
        raise NotImplementedError()

    def set_partial_values(
        self, key_start_values: List[tuple[str, int, bytes]]
    ) -> None:
        """Store values at a given key, starting at byte range_start."""
        key_start_values2 = []
        for key_start_value in key_start_values:
            key, start, value = check_key_start_value(self, key_start_value)
            check_key(self, "set_partial_values", key)
            if not isinstance(value, (bytes, memoryview)):
                raise TypeError("Store data should be bytes or memoryview.")
            start = int(start)
            key_start_values2.append((key, start, value))
        self._set_partial_values(key_start_values2)

    def _set_partial_values(self, key_start_values: List[tuple[str, int, bytes]]):
        # Default implementation, using .get()
        for key, i1, value in key_start_values:
            i2 = i1 + len(value)
            full_value = self._get(key)  # Note: assumes readable store
            if not isinstance(value, bytes):
                value = value.tobytes()
            full_value = full_value[:i1] + value + full_value[i2:]
            self.set(key, full_value)

    def erase(self, key: str) -> None:
        """Erase the given key/value pair from the store."""
        check_key(self, "erase", key)
        self._erase(key)

    def _erase(self, key: str):
        raise NotImplementedError()

    def erase_values(self, keys: List[str]) -> None:
        """Erase the given key/value pairs from the store."""
        keys = list(keys)
        for key in keys:
            check_key(self, "erase_values", key)
        self._erase_values(keys)

    def _erase_values(self, keys: List[str]):
        # Default implementation, using .erase()
        for key in keys:
            self.erase(key)

    def erase_prefix(self, prefix: str):
        """Erase all keys with the given prefix from the store.

        The prefix represents a 'directory'; it must end with a '/'.
        """
        check_prefix(self, "erase_values", prefix)
        return self._erase_prefix(prefix)

    def _erase_prefix(self, prefix: str):
        # Default implementation, using ._list_prefix()
        for key in self._list_prefix(prefix):
            self.erase(key)


class ListableStore(BaseStore):
    """A store that can list keys.

    Although ``list_prefix()`` and ``list_dir()`` are implemented in this base
    class, subclasses can likely implement them more efficiently.
    """

    def list(self) -> list[str]:
        """Retrieve all keys in the store."""
        return self._list()

    def _list(self) -> list[str]:
        raise NotImplementedError()

    def list_prefix(self, prefix: str) -> List[str]:
        """Retrieve all keys with a given prefix.

        The prefix represents a 'directory'; it must end with a '/'. This method
        lists the full (recursive) list of items in that directory.

        For example, if a store contains the keys “a/b”, “a/c/d” and “e/f/g”,
        then ``list_prefix("a/")`` would return “a/b” and “a/c/d”.
        """
        check_prefix(self, "list_prefix", prefix)
        return self._list_prefix(prefix)

    def _list_prefix(self, prefix: str) -> List[str]:
        # Default implementation, using ._list()
        prefix = "" if prefix == "/" else prefix  # Special case
        return [key for key in self._list() if key.startswith(prefix)]

    def list_dir(self, prefix: str) -> List[str]:
        """Retrieve all keys within a given directory.

        The prefix represents a 'directory'; it must end with a '/'. This method
        lists only the keys in that directory and not in that of any
        subdirectories. But it does return prefixes (i.e. directories) within
        the given directory.

        For example, if a store contains the keys “a/b”, “a/c”, “a/d/e”,
        “a/f/g”, then ``list_dir("a/")`` would return keys “a/b” and “a/c” and
        prefixes “a/d/” and “a/f/”. ``list_dir("b/")`` would return the empty
        set.
        """
        check_prefix(self, "list_dir", prefix)
        return self._list_dir(prefix)

    def _list_dir(self, prefix: str) -> List[str]:
        # Default implementation, using ._list()
        prefix = "" if prefix == "/" else prefix  # Special case
        n = len(prefix)
        keys = set()
        for key in self._list():
            if key.startswith(prefix):
                key, dash, _rest = key[n:].partition("/")
                keys.add(prefix + key + dash)
        return sorted(keys)


# %%%%% Implementations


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


def _map_sftp_error(err: BaseException) -> BaseException:
    """Map an error raised by the SFTP transport to the stores' error taxonomy.

    SFTP errors (as raised by paramiko) are usually plain OSError instances,
    often with an ``errno``. This function maps them to the builtin error that
    matches their meaning: timeouts to TimeoutError and dropped connections to
    ConnectionError (both retryable by the RetryStore), missing keys to
    FileNotFoundError, etc. Errors that are already builtin errors, or that we
    cannot interpret, are returned unchanged.
    """
    if isinstance(err, (TimeoutError, ConnectionError)):
        return err
    if isinstance(err, EOFError):
        return ConnectionError("The SFTP connection was closed.")
    if paramiko is not None and isinstance(err, paramiko.SSHException):
        return ConnectionError(str(err) or err.__class__.__name__)
    if isinstance(err, OSError):
        if err.errno == errno.ENOENT:
            return FileNotFoundError(str(err))
        elif err.errno in (errno.EACCES, errno.EPERM):
            return PermissionError(str(err))
        elif err.errno == errno.ENOTDIR:
            return NotADirectoryError(str(err))
        elif err.errno == errno.EISDIR:
            return IsADirectoryError(str(err))
        elif err.errno == errno.ETIMEDOUT:
            return TimeoutError(str(err))
        elif err.errno in (
            errno.EPIPE,
            errno.ECONNRESET,
            errno.ECONNABORTED,
            errno.ECONNREFUSED,
            errno.EHOSTUNREACH,
            errno.ENETUNREACH,
            errno.ENETDOWN,
        ):
            return ConnectionError(str(err))
    return err


class SftpStore(ReadableStore, WritableStore, ListableStore):
    """Implementation of a readable, writable and listable store, using SFTP.

    The keys are files on the remote server, relative to the given root path;
    the directory structure mirrors the keys. Missing directories are created
    when a key is set (and cached, so that setting many keys in the same
    directory is efficient).

    The connection is set up when the store is created, and owned by the store.
    When the transport fails (i.e. a TimeoutError or ConnectionError is raised),
    the store drops the connection and reconnects on the next operation. Note
    that this store does not retry by itself; wrap it in a RetryStore to retry
    such transient errors within a total timeout.

    Multiple SFTP channels can be opened over the same SSH connection (like
    Filezilla does simultaneous transfers): when ``connections`` is larger than
    one, operations run in parallel on that many channels, which can speed up
    the transfer of many small files considerably. Note that servers typically
    limit the number of sessions per SSH connection (e.g. ~10 for OpenSSH).

    This store requires the ``paramiko`` package, which can be installed with
    ``pip install simplezarr[sftp]``.
    """

    def __init__(
        self,
        host: str,
        path: str = "/",
        *,
        port: int = 22,
        username: str | None = None,
        password: str | None = None,
        key_filename: str | None = None,
        timeout: float = 5.0,
        connections: int = 1,
        allow_new_host: bool = True,
        sftp_client: object = None,
    ):
        """Create a store on the given host, rooted at the given path.

        Parameters:
            host (str): the hostname or IP address of the server.
            path (str): the path on the server that is the root of this store.
            port (int): the port to connect to (usually 22).
            username (str, optional): the username to authenticate with.
            password (str, optional): the password to authenticate with.
            key_filename (str, optional): the path to a private key file to
                authenticate with.
            timeout (float): the timeout in seconds for connecting, for each
                individual operation on a connection, and for waiting for a
                free connection from the pool.
            connections (int): the number of parallel SFTP channels to use
                (all over the same SSH connection). The default of 1 means
                that all operations are sequential.
            allow_new_host (bool): if True (default), automatically trust and
                remember host keys that are not yet in the system's known
                hosts. No protection against man-in-the-middle attacks is
                performed in that case.
            sftp_client (object, optional): an already connected SFTP client
                to use instead of creating a connection (e.g. for testing).
                The given client is used as-is; the store will not close or
                re-connect it, and it is used for all operations.
        """
        self._host = host
        self._port = int(port)
        self._username = username
        self._password = password
        self._key_filename = key_filename
        self._timeout = float(timeout)
        self._allow_new_host = bool(allow_new_host)
        self._n_connections = max(1, int(connections))
        if sftp_client is not None and self._n_connections > 1:
            raise ValueError(
                "The connections argument can only be used when the store "
                "owns the connection (i.e. no sftp_client is given)."
            )

        path = "/" + str(path or "").strip("/")
        self._path = "" if path == "/" else path

        self._lock = threading.RLock()
        self._dirs = set()  # the remote paths that we know exist as directories
        self._client = None  # the SSH client (only when we own the connection)
        self._pool = None  # the idle SFTP clients (queue, when we own it)
        self._active = set()  # the alive SFTP clients (when we own it)
        self._sftp = sftp_client  # the single SFTP client (only when injected)
        self._owns_client = sftp_client is None
        if self._owns_client:
            self._connect()

    def __repr__(self):
        username = f"{self._username}@" if self._username else ""
        host = f"{self._host}:{self._port}" if self._host else ""
        return f"<SftpStore '{username}{host}{self._path}/'>"

    @property
    def path(self) -> str:
        """The path on the server that represents the root of this store."""
        return self._path or "/"

    def size(self, key: str) -> int:
        """The size (in bytes) of the value at the given key."""
        p = self._key_to_path(key)
        return self._with_sftp(lambda sftp: sftp.stat(p).st_size)

    def close(self):
        """Close the connection(s), if the store owns them."""
        with self._lock:
            self._drop()

    def _connect(self):
        self._client = self._create_ssh_client()
        self._pool = queue.Queue()
        self._active = set()

    def _create_ssh_client(self):
        if paramiko is None:
            raise ImportError(
                f"The {self.__class__.__name__} requires the 'paramiko' package, "
                "install it with: pip install simplezarr[sftp]"
            )
        client = paramiko.SSHClient()
        try:
            client.load_system_host_keys()
            if self._allow_new_host:
                client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(
                self._host,
                port=self._port,
                username=self._username,
                password=self._password,
                key_filename=self._key_filename,
                timeout=self._timeout,
            )
        except paramiko.AuthenticationException as err:
            raise PermissionError(
                f"Could not authenticate to {self._host!r}: {err}"
            ) from err
        except paramiko.SSHException as err:
            raise ConnectionError(
                f"Could not connect to {self._host!r}: {err}"
            ) from err
        return client

    def _open_sftp(self):
        # The caller must hold the lock, and the (owned) SSH connection must
        # be alive. Channels are cheap: many can exist over the same SSH
        # connection; the server limits their number (e.g. ~10 for OpenSSH).
        sftp = self._client.open_sftp()
        get_channel = getattr(sftp, "get_channel", None)
        if get_channel is not None:
            channel = get_channel()
            if channel is not None:
                channel.settimeout(self._timeout)
        return sftp

    def _drop(self):
        # Close the connection(s), if we own them. Called when the transport
        # fails or on close(), so that the next operation re-connects.
        if not self._owns_client:
            return
        with self._lock:
            client = self._client
            pool = self._pool if self._pool is not None else queue.Queue()
            active = self._active if self._active else set()
            self._client = None
            self._pool = queue.Queue()
            self._active = set()
        for sftp in list(pool.queue) + list(active):
            try:
                sftp.close()
            except Exception:
                pass
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def _acquire(self):
        # Get an available SFTP client. Creates new channels up to
        # ``connections``, and otherwise waits (up to the timeout) for a
        # channel to become available. The transport is re-established when
        # it died, so that the next attempt (e.g. by the RetryStore)
        # reconnects.
        deadline = time.perf_counter() + self._timeout
        while True:
            with self._lock:
                transport = self._client.get_transport() if self._client else None
                if transport is None or not transport.is_active():
                    self._drop()
                    self._connect()
                try:
                    return self._pool.get_nowait()
                except queue.Empty:
                    if len(self._active) < self._n_connections:
                        sftp = self._open_sftp()
                        self._active.add(sftp)
                        return sftp
            # All channels are in use: wait for one to be released
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for a free SFTP connection "
                    f"({self._n_connections} available)."
                )
            try:
                return self._pool.get(timeout=remaining)
            except queue.Empty:
                pass  # Loop: re-check the transport, and try again

    def _release(self, sftp, broken: bool):
        # Return an SFTP client to the pool, or close it when it is broken.
        if not self._owns_client:
            return
        if broken:
            self._active.discard(sftp)
            try:
                sftp.close()
            except Exception:
                pass
        else:
            self._pool.put(sftp)

    @staticmethod
    def _run_op(sftp, op):
        try:
            return op(sftp)
        except BaseException as err:
            mapped = _map_sftp_error(err)
            if mapped is not err:
                raise mapped from err
            raise

    def _with_sftp(self, op):
        if not self._owns_client:
            # The injected client is used for all operations; serialize
            # access with a lock, since SFTP clients are not thread-safe.
            with self._lock:
                return self._run_op(self._sftp, op)
        # Transient errors (mapped to TimeoutError/ConnectionError) mean the
        # channel is suspect: it is closed and replaced on next use.
        sftp = self._acquire()
        broken = False
        try:
            return self._run_op(sftp, op)
        except BaseException:
            broken = True
            raise
        finally:
            self._release(sftp, broken)

    def _key_to_path(self, key: str) -> str:
        parts = [p for p in key.split("/") if p]
        root = self._path
        return "/".join([root, *parts]) if root else "/" + "/".join(parts)

    def _path_to_key(self, path: str) -> str:
        return path[len(self._path) + 1 :]

    def _mkdirs(self, sftp, dir_path: str) -> None:
        # Create all missing directories, like Path.mkdir(parents=True).
        p = ""
        for part in [x for x in dir_path.split("/") if x]:
            p += "/" + part
            if p in self._dirs:
                continue
            try:
                attr = sftp.stat(p)
            except OSError as err:
                if err.errno != errno.ENOENT:
                    raise
                sftp.mkdir(p)
                self._dirs.add(p)
                continue
            if attr.st_mode and stat.S_ISDIR(attr.st_mode):
                self._dirs.add(p)
            # Else the path exists as a file: the write that follows will
            # fail with a NotADirectoryError, which is what we want.

    def _get(self, key: str) -> bytes:
        p = self._key_to_path(key)

        def op(sftp):
            with sftp.open(p, "rb") as f:
                if hasattr(f, "prefetch"):
                    # Pipeline the reads, instead of doing a round-trip for
                    # each 32 kB packet, which is slow on high-latency links.
                    f.prefetch()
                return f.read()

        return self._with_sftp(op)

    def _get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        def op(sftp):
            # Group the ranges by key, so that each file is opened only once
            indices_by_key = {}
            for i, (key, _start, _length) in enumerate(key_ranges):
                indices_by_key.setdefault(key, []).append(i)
            result = [None] * len(key_ranges)
            for key, indices in indices_by_key.items():
                p = self._key_to_path(key)
                with sftp.open(p, "rb") as f:
                    for i in indices:
                        _key, start, length = key_ranges[i]
                        if start < 0:
                            start += sftp.stat(p).st_size
                        f.seek(start)
                        if length is None or length > 32 * 1024:
                            # Pipeline the reads, instead of doing a round-trip
                            # for each 32 kB packet, which is slow on
                            # high-latency links. Prefetch only up to the end
                            # of the requested range, not the whole file.
                            prefetch = getattr(f, "prefetch", None)
                            if prefetch is not None:
                                prefetch(None if length is None else start + length)
                        result[i] = f.read(length)
            return result

        return self._with_sftp(op)

    def _set(self, key: str, value: bytes):
        if isinstance(value, memoryview) and not value.c_contiguous:
            value = value.tobytes()
        p = self._key_to_path(key)

        def op(sftp):
            self._mkdirs(sftp, posixpath.dirname(p))
            with sftp.open(p, "wb") as f:
                f.write(value)

        return self._with_sftp(op)

    def _set_partial_values(self, key_start_values: List[tuple[str, int, bytes]]):
        def op(sftp):
            for key, start, value in key_start_values:
                if isinstance(value, memoryview) and not value.c_contiguous:
                    value = value.tobytes()
                with sftp.open(self._key_to_path(key), "r+b") as f:
                    f.seek(start)
                    f.write(value)

        return self._with_sftp(op)

    def _erase(self, key: str):
        p = self._key_to_path(key)
        return self._with_sftp(lambda sftp: sftp.remove(p))

    # def _erase_values(self, keys: List[str]):  ->  use default implementation

    def _walk(self, sftp, dir_path: str) -> list[str]:
        # Recursive listing of all files under the given directory, as keys.
        try:
            entries = sftp.listdir_attr(dir_path)
        except OSError as err:
            if err.errno in (errno.ENOENT, errno.ENOTDIR):
                return []
            raise
        keys = []
        for entry in entries:
            if entry.filename in (".", ".."):
                continue
            path = dir_path.rstrip("/") + "/" + entry.filename
            if entry.st_mode and stat.S_ISDIR(entry.st_mode):
                keys.extend(self._walk(sftp, path))
            else:
                keys.append(self._path_to_key(path))
        return keys

    def _list(self) -> list[str]:
        return self._with_sftp(lambda sftp: sorted(self._walk(sftp, self._path or "/")))

    def _list_prefix(self, prefix: str) -> list[str]:
        prefix = "" if prefix == "/" else prefix  # Special case
        p = self._key_to_path(prefix)
        return self._with_sftp(lambda sftp: sorted(self._walk(sftp, p)))

    def _list_dir(self, prefix: str) -> list[str]:
        prefix = "" if prefix == "/" else prefix  # Special case
        p = self._key_to_path(prefix)

        def op(sftp):
            try:
                entries = sftp.listdir_attr(p)
            except OSError as err:
                if err.errno in (errno.ENOENT, errno.ENOTDIR):
                    return []
                raise
            keys = set()
            for entry in entries:
                if entry.filename in (".", ".."):
                    continue
                is_dir = bool(entry.st_mode and stat.S_ISDIR(entry.st_mode))
                keys.add(prefix + entry.filename + ("/" if is_dir else ""))
            return sorted(keys)

        return self._with_sftp(op)


# %%%%% Zip stores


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


# %%%%% Implementations


class WrapperStore(ReadableStore, WritableStore, ListableStore):
    """A store that wraps another store.

    Subclasses can implement a method ``_hook(method, args, result)`` to implement specific behaviour on each API call.
    """

    def __init__(self, store: ReadableStore | WritableStore | ListableStore):
        self._sub = store

    @property
    def sub(self):
        """The sub-store for this wrapper store."""
        return self._sub

    def _hook(self, method, args, result):
        """The hook that gets called on each API call."""
        pass

    def _get(self, key: str) -> bytes:
        result = self._sub.get(key)
        self._hook("get", (key,), result)
        return result

    def size(self, key: str) -> int:
        # Forward to the sub-store, if it implements size()
        size_method = getattr(self._sub, "size", None)
        if not callable(size_method):
            raise AttributeError(
                f"{self._sub.__class__.__name__} does not implement size()."
            )
        result = size_method(key)
        self._hook("size", (key,), result)
        return result

    def _get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        result = self._sub._get_partial_values(key_ranges)
        self._hook("get_partial_values", (key_ranges,), result)
        return result

    def _set(self, key: str, value: bytes):
        result = self._sub._set(key, value)
        self._hook("set", (key, value), result)
        return result

    def _set_partial_values(self, key_start_values: List[tuple[str, int, bytes]]):
        result = self._sub._set_partial_values(key_start_values)
        self._hook("set_partial_values", (key_start_values,), result)
        return result

    def _erase(self, key: str):
        result = self._sub._erase(key)
        self._hook("erase", (key,), result)
        return result

    def _erase_values(self, keys: List[str]):
        result = self._sub._erase_values(keys)
        self._hook("erase_values", (keys,), result)
        return result

    def _erase_prefix(self, prefix: str):
        result = self._sub._erase_prefix(prefix)
        self._hook("erase_prefix", (prefix,), result)
        return result

    def _list(self) -> list[str]:
        result = self._sub._list()
        self._hook("list", (), result)
        return result

    def _list_prefix(self, prefix: str) -> list[str]:
        result = self._sub._list_prefix(prefix)
        self._hook("list_prefix", (prefix,), result)
        return result

    def _list_dir(self, prefix: str) -> list[str]:
        result = self._sub._list_dir(prefix)
        self._hook("list_dir", (prefix,), result)
        return result


class SlowStore(WrapperStore):
    """A store that has a fixed or variable time delay for reads and writes.

    The delay for each ``get`` is
    ``random.uniform(max(0, base_delay - delay_variation), base_delay + delay_variation)``
    """

    def __init__(
        self,
        store: ReadableStore | WritableStore | ListableStore,
        *,
        base_delay: float = 0.1,
        delay_variation: float = 0.0,
        bits_per_second: float = 0.0,
        chance_to_timeout: float = 0.0,
        chance_to_fail_on_chunks: float = 0.0,
    ):
        super().__init__(store)
        self._base_delay = max(0.0, base_delay)
        self._delay_variation = max(0.0, delay_variation)
        self._bits_per_second = max(0.0, bits_per_second)
        self._chance_to_timeout = max(0.0, min(1.0, chance_to_timeout))
        self._chance_to_fail_on_chunks = max(0.0, min(1.0, chance_to_fail_on_chunks))

    def _sleep(self, nbytes: int):
        delay = base_delay = self._base_delay
        delay_variation = self._delay_variation

        if delay_variation:
            delay = random.uniform(
                max(0, base_delay - delay_variation), base_delay + delay_variation
            )

        if self._bits_per_second > 0:
            delay += (nbytes * 8) / self._bits_per_second

        if delay > 0:
            time.sleep(delay)

        if self._chance_to_timeout:
            if random.uniform(0, 1) < self._chance_to_timeout:
                raise TimeoutError("The Zarr store operation timed out.")

    def _hook(self, method, args, result):
        # read delay
        if method == "get":
            self._sleep(len(result))

            if self._chance_to_fail_on_chunks and not args[0].endswith(".json"):
                if random.uniform(0, 1) < self._chance_to_fail_on_chunks:
                    raise IOError(
                        f"The Zarr store could not load {args[0]!r} for some reason."
                    )

        elif method == "get_partial_values":
            self._sleep(sum(len(x) for x in result))

        # write delay
        elif method == "set":
            _key, value = args
            self._sleep(len(value))

        elif method == "set_partial_values":
            (key_start_values,) = args
            self._sleep(sum(len(value) for _, _, value in key_start_values))

        # base delay
        else:
            self._sleep(0)


def _retry_transient(
    op, op_name, timeout, retry_on, max_attempts, base_sleep, max_sleep
):
    """Run the given zero-argument callable and retry transient errors until the total timeout.

    The delay between attempts increases exponentially (with jitter), and never
    sleeps beyond the remaining time. When the total timeout has passed (or the
    max number of attempts is reached), a TimeoutError is raised, with the last
    retryable error as its cause. Any other error propagates immediately.
    """
    deadline = time.perf_counter() + timeout
    attempt = 0
    while True:
        attempt += 1
        try:
            return op()
        except retry_on as err:
            remaining = deadline - time.perf_counter()
            if remaining <= 0 or (attempt >= max_attempts):
                raise TimeoutError(
                    f"{op_name} failed after {attempt} tries; last error: {err!r}"
                ) from err
            delay = min(base_sleep * 2**attempt, max_sleep, remaining)
            time.sleep(delay * random.uniform(0.5, 1.0))


class RetryStore(WrapperStore):
    """A store wrapper that retries transient errors until a total timeout.

    Errors that match ``retry_on`` (by default TimeoutError and ConnectionError) are
    retried with an increasing delay, until the total timeout has passed, after which
    a TimeoutError is raised, with the last error as its cause. Any other error
    (e.g. FileNotFoundError or PermissionError) is raised immediately.

    This means that downstream code can catch IOError and treat it as a genuine
    error: the retrying is the responsibility of this store. Note that the
    wrapped store is responsible for per-attempt timeouts on its transport;
    this wrapper cannot interrupt an attempt that hangs.
    """

    def __init__(
        self,
        store: ReadableStore | WritableStore | ListableStore,
        *,
        timeout: float = 10.0,
        retry_on: tuple = (TimeoutError, ConnectionError),
        max_attempts: int = 100,
        base_sleep: float = 0.05,
        max_sleep: float = 0.5,
    ):
        super().__init__(store)
        self._timeout = float(timeout)
        self._retry_on = tuple(retry_on)
        self._max_attempts = int(max_attempts)
        self._base_sleep = float(base_sleep)
        self._max_sleep = float(max_sleep)

    def __repr__(self):
        return f"<{self.__class__.__name__} timeout={self._timeout} of {self._sub!r}>"

    def _retry(self, op_name, op):
        return _retry_transient(
            op,
            op_name,
            timeout=self._timeout,
            retry_on=self._retry_on,
            max_attempts=self._max_attempts,
            base_sleep=self._base_sleep,
            max_sleep=self._max_sleep,
        )

    # Below, each hook wraps the sub-store call in the retry logic. The
    # public get()/set()/list()/... methods are inherited, so key validation
    # stays in one place and cannot recurse.

    def _get(self, key: str) -> bytes:
        return self._retry("get", lambda: self._sub.get(key))

    def size(self, key: str) -> int:
        return self._retry("size", lambda: self._sub.size(key))

    def _get_partial_values(
        self, key_ranges: List[tuple[str, int, int | None]]
    ) -> list[bytes]:
        return self._retry(
            "get_partial_values", lambda: self._sub._get_partial_values(key_ranges)
        )

    def _set(self, key: str, value: bytes):
        return self._retry("set", lambda: self._sub._set(key, value))

    def _set_partial_values(self, key_start_values: List[tuple[str, int, bytes]]):
        return self._retry(
            "set_partial_values",
            lambda: self._sub._set_partial_values(key_start_values),
        )

    def _erase(self, key: str):
        return self._retry("erase", lambda: self._sub._erase(key))

    def _erase_values(self, keys: List[str]):
        return self._retry("erase_values", lambda: self._sub._erase_values(keys))

    def _erase_prefix(self, prefix: str):
        return self._retry("erase_prefix", lambda: self._sub._erase_prefix(prefix))

    def _list(self) -> list[str]:
        return self._retry("list", self._sub._list)

    def _list_prefix(self, prefix: str) -> List[str]:
        return self._retry("list_prefix", lambda: self._sub._list_prefix(prefix))

    def _list_dir(self, prefix: str) -> List[str]:
        return self._retry("list_dir", lambda: self._sub._list_dir(prefix))


# More store ideas:
#
# class LoggingStore:
# class S3Store:
# class HttpStore:
