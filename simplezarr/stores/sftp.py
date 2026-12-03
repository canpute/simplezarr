from __future__ import annotations

import errno
import posixpath
import queue
import stat
import threading
import time

try:
    import paramiko
except ImportError:
    paramiko = None

from .base import ReadableStore, WritableStore, ListableStore

List = list  # for typing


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
