from pathlib import Path
import errno
import io
import shutil
import stat
import tempfile
import threading
import time
import zipfile

from simplezarr.stores import (
    BaseStore,
    ReadableStore,
    WritableStore,
    ListableStore,
    SlowStore,
    SftpStore,
    ZipStore,
    ZipDirStore,
    RetryStore,
)
from simplezarr.stores.sftp import _map_sftp_error
from simplezarr.stores.base import check_key, check_prefix
from simplezarr.stores import MemoryStore, LocalStore, WrapperStore
from simplezarr.nodes import open_zarr, ZarrGroup, ZarrArray

import pytest
import numpy as np


List = list

STORE = {
    "foo": b"hi foo",
    "bar": b"hi bar",
    "dir1/foo": b"hi foo",
    "dir1/bar": b"hi bar",
    "dir2/index": b"hi index",
    "dir2/sub/foo": b"hi foo",
    "dir2/sub/bar": b"hi bar",
}

test_dir1 = Path(__file__).absolute().parent / "test-data"

# A separate directory for zip test artifacts, so that they don't show up
# in the LocalStore conformance tests (which list test_dir1)
zip_tmp_dir = Path(tempfile.mkdtemp(prefix="simplezarr-zip-tests-"))


def setup_module():
    shutil.rmtree(test_dir1, ignore_errors=True)
    for k, v in STORE.items():
        f = test_dir1.joinpath(*k.split("/"))
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(v)


def teardown_module():
    shutil.rmtree(test_dir1)
    shutil.rmtree(zip_tmp_dir, ignore_errors=True)


# %%%%% Define classes that minimally extend the base classes so they can be tested easily


class StoreThatFillsTheGaps:
    def __init__(self):
        self._store = STORE.copy()

    def _get(self, key: str) -> bytes:
        try:
            return self._store[key]
        except KeyError:
            raise FileNotFoundError(f"get(): key {key!r} does not exist.") from None

    def _set(self, key: str, value: bytes):
        dir = ""
        for d in key.split("/")[:-1]:
            dir += f"{d}/"
            if dir[:-1] in self._store:
                raise NotADirectoryError(
                    f"Cannot set {key!r} because {dir[:-1]!r} exists."
                )
        key_as_dir = key + "/"
        if any(k.startswith(key_as_dir) for k in self._store.keys()):
            raise IsADirectoryError(f"Cannot set {key!r} because its a dir.")
        if not isinstance(value, bytes):
            value = value.tobytes()
        self._store[key] = value

    def _erase(self, key: str):
        try:
            self._store.pop(key)
        except KeyError:
            raise FileNotFoundError(f"erase(): key {key!r} does not exist.") from None

    def _list(self) -> list[str]:
        return sorted(self._store.keys())


class ReadableStoreTestable(StoreThatFillsTheGaps, ReadableStore):
    pass


class WritableStoreTestable(StoreThatFillsTheGaps, WritableStore):
    def _list_prefix(self, prefix: str) -> List[str]:
        prefix = "" if prefix == "/" else prefix  # Special case
        return [key for key in self._list() if key.startswith(prefix)]


class ListableStoreTestable(StoreThatFillsTheGaps, ListableStore):
    pass


class MemoryStoreTestable(MemoryStore):
    def __init__(self):
        super().__init__(STORE)


class LocalStoreTestable(LocalStore):
    def __init__(self):
        super().__init__(test_dir1)


class WrapperStoreTestable(WrapperStore):
    def __init__(self):
        super().__init__(MemoryStore(STORE))


class SlowStoreTestable(SlowStore):
    def __init__(self):
        super().__init__(
            MemoryStore(STORE),
            base_delay=0.001,
            bits_per_second=10_000,
            delay_variation=0.001,
        )


class RetryStoreTestable(RetryStore):
    def __init__(self):
        super().__init__(MemoryStore(STORE), base_sleep=0.001, max_sleep=0.002)


# %%%%% An in-memory fake of an SFTP server, so that the SftpStore can be tested
# without paramiko or a server. It mimics the semantics of a real SFTP server:
# files are stored under absolute posix paths, and errors are raised as OSError
# instances (with an errno), like paramiko does.


class FakeSftpAttr:
    def __init__(self, filename, st_mode, st_size=0):
        self.filename = filename
        self.st_mode = st_mode
        self.st_size = st_size


class FakeSftpFile:
    def __init__(self, fs, path, mode):
        self._fs = fs
        self._path = path
        self._mode = mode
        self._pos = 0
        if mode in ("w", "wb"):
            fs._files[path] = bytearray()

    def seek(self, pos):
        self._pos = pos
        return self._pos

    def read(self, length=None):
        data = self._fs._files[self._path]
        i2 = len(data) if length is None else min(len(data), self._pos + length)
        result = bytes(data[self._pos : i2])
        self._pos = i2
        return result

    def write(self, value):
        data = self._fs._files[self._path]
        value = bytes(value)
        data[self._pos : self._pos + len(value)] = value
        self._pos += len(value)
        return len(value)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class FakeSftpClient:
    """In-memory stand-in for a paramiko SFTPClient."""

    def __init__(self, fields=None):
        self._files = {}  # absolute posix path -> bytearray
        self.closed = False
        if fields:
            for key, value in fields.items():
                self._files["/" + key] = bytearray(value)

    def close(self):
        self.closed = True

    def _is_dir(self, path):
        # Directories are registered implicitly, by the files that are in them
        return any(k.startswith(path.rstrip("/") + "/") for k in self._files)

    def _check_ancestors(self, path):
        # Raise if any ancestor of the given path is a file
        parts = [p for p in path.split("/") if p]
        for i in range(1, len(parts)):
            p = "/" + "/".join(parts[:i])
            if p in self._files:
                raise OSError(errno.ENOTDIR, "Not a directory", p)

    def open(self, path, mode="r"):
        self._check_ancestors(path)
        if mode in ("w", "wb"):
            if path in self._files or self._is_dir(path):
                raise OSError(errno.EISDIR, "Is a directory", path)
            return FakeSftpFile(self, path, mode)
        if self._is_dir(path):
            raise OSError(errno.EISDIR, "Is a directory", path)
        if path not in self._files:
            raise OSError(errno.ENOENT, "No such file", path)
        return FakeSftpFile(self, path, mode)

    def remove(self, path):
        if path not in self._files:
            raise OSError(errno.ENOENT, "No such file", path)
        del self._files[path]

    def mkdir(self, path):
        self._check_ancestors(path)
        if path in self._files:
            raise OSError(errno.EEXIST, "File exists", path)
        if self._is_dir(path):
            raise OSError(errno.EEXIST, "File exists", path)
        # Else no-op: directories are registered implicitly

    def stat(self, path):
        if path in self._files:
            return FakeSftpAttr(path, stat.S_IFREG | 0o644, len(self._files[path]))
        if self._is_dir(path):
            return FakeSftpAttr(path, stat.S_IFDIR | 0o755)
        raise OSError(errno.ENOENT, "No such file", path)

    def listdir_attr(self, path):
        if path in self._files:
            raise OSError(errno.ENOTDIR, "Not a directory", path)
        if not self._is_dir(path):
            raise OSError(errno.ENOENT, "No such file or directory", path)
        prefix = path.rstrip("/") + "/"
        entries = {}  # filename -> is a dir
        for p in self._files:
            if p.startswith(prefix):
                rest = p[len(prefix) :]
                name, _, _ = rest.partition("/")
                entries[name] = "/" in rest
        return [
            FakeSftpAttr(name, (stat.S_IFDIR if is_dir else stat.S_IFREG) | 0o644)
            for name, is_dir in entries.items()
        ]


class SftpStoreTestable(SftpStore):
    def __init__(self):
        super().__init__("", "/", sftp_client=FakeSftpClient(STORE))


def _zip_bytes(fields: dict, root_folder: str | None = None) -> bytes:
    # Create a zip file (in memory) with the given fields as entries
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for key, value in fields.items():
            name = f"{root_folder}/{key}" if root_folder else key
            zf.writestr(name, value)
    return buffer.getvalue()


class ZipStoreTestable(ZipStore):
    def __init__(self):
        zip_path = zip_tmp_dir / "store.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for k, v in STORE.items():
                zf.writestr(k, v)
        super().__init__(zip_path)


class FlakySftpClient(FakeSftpClient):
    """A fake SFTP client that raises on the first ``fail_times`` open() calls."""

    def __init__(self, fail_times=0, exc=None):
        super().__init__(STORE)
        self._fail_times = fail_times
        self._exc = TimeoutError("flaky sftp: too slow") if exc is None else exc
        self.calls = 0

    def open(self, path, mode="r"):
        self.calls += 1
        if self.calls <= self._fail_times:
            raise self._exc
        return super().open(path, mode)


class FlakyStore(MemoryStore):
    """A MemoryStore that raises the given exception on the first ``fail_times``
    calls of each operation. For testing retry behavior.
    """

    def __init__(self, fail_times=0, exc=None, fields=None):
        self._fail_times = fail_times
        self._exc = TimeoutError("flaky store: too slow") if exc is None else exc
        self.calls = {}  # op name -> number of calls
        super().__init__()
        if fields:
            self._dict.update(fields)

    def _tick(self, op):
        count = self.calls.get(op, 0) + 1
        self.calls[op] = count
        if count <= self._fail_times:
            raise self._exc

    def _get(self, key):
        self._tick("get")
        return super()._get(key)

    def _set(self, key, value):
        self._tick("set")
        return super()._set(key, value)

    def _erase(self, key):
        self._tick("erase")
        return super()._erase(key)

    def _list(self):
        self._tick("list")
        return super()._list()

    # The methods below are implemented directly on the internal dict, because
    # the default implementations call other (also flaky) methods, which would
    # make the attempt counts depend on the nesting of the default methods.

    def _get_partial_values(self, key_ranges):
        self._tick("get_partial_values")
        result = []
        for key, i1, length in key_ranges:
            i2 = None if length is None else i1 + length
            result.append(self._dict[key][i1:i2])
        return result

    def _list_dir(self, prefix):
        self._tick("list_dir")
        prefix = "" if prefix == "/" else prefix  # Special case
        n = len(prefix)
        keys = set()
        for key in self._dict:
            if key.startswith(prefix):
                key2, dash, _rest = key[n:].partition("/")
                keys.add(prefix + key2 + dash)
        return sorted(keys)


# %%%%% Test all stores


store_classes = [
    ReadableStoreTestable,
    WritableStoreTestable,
    ListableStoreTestable,
    MemoryStoreTestable,
    LocalStoreTestable,
    SftpStoreTestable,
    ZipStoreTestable,
    WrapperStoreTestable,
    SlowStoreTestable,
    RetryStoreTestable,
]


@pytest.mark.parametrize("cls", store_classes)
def test_read(cls):
    assert isinstance(cls, type)
    assert issubclass(cls, BaseStore)
    if not issubclass(cls, ReadableStore):
        pytest.skip()

    store = cls()

    assert store.get("foo") == b"hi foo"
    assert store.get("dir1/bar") == b"hi bar"
    assert store.get("dir2/sub/bar") == b"hi bar"

    key_ranges = [("bar", 3, 2), ("dir2/sub/foo", 3, None)]

    assert store.get_partial_values(key_ranges[0:1]) == [b"ba"]
    assert store.get_partial_values(key_ranges[1:]) == [b"foo"]
    assert store.get_partial_values(key_ranges) == [b"ba", b"foo"]

    with pytest.raises(FileNotFoundError):
        store.get("doesnotexist")

    with pytest.raises(FileNotFoundError):
        store.get_partial_values([("doesnotexist", 1, 2)])

    with pytest.raises(TypeError):
        store.get_partial_values("foo")

    with pytest.raises(TypeError):
        store.get_partial_values(["foo"])


@pytest.mark.parametrize("cls", store_classes)
def test_list(cls):
    assert isinstance(cls, type)
    assert issubclass(cls, BaseStore)
    if not issubclass(cls, ListableStore):
        pytest.skip()

    store = cls()

    files = store.list()
    assert files == sorted(STORE.keys())

    assert store.list_prefix("/") == files
    assert store.list_prefix("dir1/") == ["dir1/bar", "dir1/foo"]
    assert store.list_prefix("dir2/") == ["dir2/index", "dir2/sub/bar", "dir2/sub/foo"]
    assert store.list_prefix("dir2/sub/") == ["dir2/sub/bar", "dir2/sub/foo"]
    assert store.list_prefix("doesnotexist/") == []

    assert store.list_dir("/") == ["bar", "dir1/", "dir2/", "foo"]
    assert store.list_dir("dir1/") == ["dir1/bar", "dir1/foo"]
    assert store.list_dir("dir2/") == ["dir2/index", "dir2/sub/"]
    assert store.list_dir("dir2/sub/") == ["dir2/sub/bar", "dir2/sub/foo"]
    assert store.list_dir("doesnotexist/") == []

    with pytest.raises(ValueError):
        store.list_prefix("dir1")  # must end with '/'

    with pytest.raises(ValueError):
        store.list_dir("dir1")  # must end with '/'


@pytest.mark.parametrize("cls", store_classes)
def test_write(cls):
    assert isinstance(cls, type)
    assert issubclass(cls, BaseStore)
    if not issubclass(cls, WritableStore):
        pytest.skip()

    store = cls()

    store.set("spam", b"hi spam")
    store.set("dir3/sub/spam", b"hi spam")

    mem1 = memoryview(b"012345")
    mem2 = mem1[::2]  # not contiguous
    store.set("spam2", mem1)
    store.set("spam3", mem2)

    with pytest.raises(TypeError):
        store.set("spam4", [b"cannot_write_a_list"])
    with pytest.raises(TypeError):
        store.set("spam4", np.array([1, 2, 3]))

    if True:  # isinstance(store, ReadableStore):
        assert store._get("spam") == b"hi spam"
        assert store._get("dir3/sub/spam") == b"hi spam"
        assert store._get("spam2") == b"012345"
        assert store._get("spam3") == b"024"
    if True:  # isinstance(store, ListableStore):
        assert "spam" in store._list()
        assert "dir3/sub/spam" in store._list()

    store.set_partial_values([("foo", 1, b"a-")])
    if True:  # isinstance(store, ReadableStore):
        assert store._get("foo") == b"ha-foo"

    store.set_partial_values([("foo", 3, mem2)])
    if True:  # isinstance(store, ReadableStore):
        assert store._get("foo") == b"ha-024"

    with pytest.raises(TypeError):
        store.set_partial_values([("spam", 1, b"a-", 0)])
    with pytest.raises(IOError):
        store.set_partial_values([("doesnotexist", 1, b"a-")])
    with pytest.raises(TypeError):
        store.set_partial_values([("spam", 1, "not-bytes")])

    # Cannot create a dir for a file with that name
    with pytest.raises(IOError):
        store.set("foo/eggs", b"hi eggs")
    with pytest.raises(IOError):
        store.set("dir2/sub/bar/eggs", b"hi eggs")
    with pytest.raises(IOError):
        store.set("dir2", b"hi dir2")

    # Erase

    store.erase("foo")
    with pytest.raises(FileNotFoundError):
        store._get("foo")
    store.set("foo/eggs", b"hi eggs")

    store.erase("dir2/sub/bar")
    with pytest.raises(FileNotFoundError):
        store._get("dir2/sub/bar")
    store.set("dir2/sub/bar/eggs", b"hi eggs")

    with pytest.raises(FileNotFoundError):
        store.erase("doesnotexist")
    with pytest.raises(FileNotFoundError):
        store.erase("foo")

    # Erase values

    store.erase_values(["bar", "dir1/bar"])
    assert "bar" not in store._list()
    assert "dir1/bar" not in store._list()

    with pytest.raises(FileNotFoundError):
        store.erase_values(["doesnotexist"])

    # Erase prefix

    store.erase_prefix("dir2/")
    store.erase_prefix("dir3/")
    assert store._list() == ["dir1/foo", "foo/eggs", "spam", "spam2", "spam3"]

    store.erase_prefix("foo/")
    assert store._list() == ["dir1/foo", "spam", "spam2", "spam3"]

    store.erase_prefix("/")
    assert store._list() == []

    store.erase_prefix("doesnotexist/")  # This is fine


def test_memory_store():
    store = MemoryStoreTestable()
    assert isinstance(store.dict, dict)
    assert store.dict == STORE
    assert store.nbytes > 10
    store.dict.clear()
    assert store.nbytes == 0


def test_local_store():
    store = LocalStoreTestable()
    assert isinstance(store.path, Path)
    assert "test-data" in str(store.path)
    assert "test-data" in repr(store)


def test_sftp_store_paths():
    # The keys map to files on the server, relative to the root path
    fake = FakeSftpClient()
    store = SftpStore("", "/", sftp_client=fake)
    store.set("a/b", b"hi ab")
    assert sorted(fake._files) == ["/a/b"]
    assert store.list() == ["a/b"]
    assert "SftpStore" in repr(store)

    # And with a non-root path
    fake = FakeSftpClient()
    store = SftpStore("", "data/store", sftp_client=fake)
    assert store.path == "/data/store"
    store.set("a/b", b"hi ab")
    store.set("a/c", b"hi ac")
    assert sorted(fake._files) == ["/data/store/a/b", "/data/store/a/c"]
    assert store.list() == ["a/b", "a/c"]
    assert store.list_prefix("a/") == ["a/b", "a/c"]
    assert store.list_dir("/") == ["a/"]
    assert store.list_dir("a/") == ["a/b", "a/c"]

    # Keys are always server paths, also for partial reads/writes
    assert store.get_partial_values([("a/b", 3, 2)]) == [b"ab"]
    store.set_partial_values([("a/b", 0, b"HI")])
    assert fake._files["/data/store/a/b"] == b"HI ab"


def test_sftp_store_errors():
    store = SftpStoreTestable()

    # Missing keys map to FileNotFoundError (retryable errors map to
    # TimeoutError/ConnectionError, see the other tests)
    with pytest.raises(FileNotFoundError):
        store.get("doesnotexist")
    with pytest.raises(FileNotFoundError):
        store.get_partial_values([("doesnotexist", 0, 2)])
    with pytest.raises(FileNotFoundError):
        store.set_partial_values([("doesnotexist", 0, b"x")])
    with pytest.raises(FileNotFoundError):
        store.erase("doesnotexist")

    # Cannot treat a file as a dir
    with pytest.raises(NotADirectoryError):
        store.set("foo/eggs", b"hi eggs")
    store._dirs.clear()  # Also try again without the dir cache
    with pytest.raises(NotADirectoryError):
        store.set("foo/eggs", b"hi eggs")

    # Cannot treat a dir as a file
    with pytest.raises(IsADirectoryError):
        store.set("dir1", b"hi dir1")


def test_sftp_store_map_errors():
    # Builtin errors (including TypeError etc.) are returned unchanged
    for err in [
        TimeoutError("too slow"),
        ConnectionError("broken"),
        FileNotFoundError("nope"),
        PermissionError("no"),
        TimeoutError(),
        TypeError("wrong type"),
        ValueError("wrong value"),
        OSError("something generic"),
    ]:
        assert _map_sftp_error(err) is err

    # EOFError means the connection was closed
    assert isinstance(_map_sftp_error(EOFError()), ConnectionError)

    # OSErrors with an errno map to the builtin error of the taxonomy
    cases = [
        (errno.ENOENT, FileNotFoundError),
        (errno.EACCES, PermissionError),
        (errno.EPERM, PermissionError),
        (errno.ENOTDIR, NotADirectoryError),
        (errno.EISDIR, IsADirectoryError),
        (errno.ETIMEDOUT, TimeoutError),
        (errno.ECONNREFUSED, ConnectionError),
        (errno.ECONNRESET, ConnectionError),
        (errno.EPIPE, ConnectionError),
        (errno.EBADF, OSError),  # anything else stays an OSError
    ]
    for errno_, cls in cases:
        mapped = _map_sftp_error(OSError(errno_, "fake"))
        assert isinstance(mapped, cls), f"errno {errno_} should map to {cls.__name__}"
        assert isinstance(mapped, OSError)


def test_sftp_store_retry_integration():
    # A transient error from the SFTP transport is retried by the RetryStore
    flaky = FlakySftpClient(fail_times=1)
    store = RetryStore(SftpStore("", "/", sftp_client=flaky), base_sleep=0.001)
    assert store.get("foo") == b"hi foo"
    assert flaky.calls == 2

    # And with all attempts failing, the RetryStore raises a TimeoutError
    flaky = FlakySftpClient(fail_times=10_000)
    store = RetryStore(
        SftpStore("", "/", sftp_client=flaky),
        timeout=0.05,
        base_sleep=0.001,
        max_sleep=0.002,
    )
    with pytest.raises(TimeoutError):
        store.get("foo")
    assert flaky.calls > 1  # It retried rather than fail immediately


def _make_pooled_store(state, connections, client_factory):
    """Create a SftpStore with a fake SSH connection, so that the channel
    pool can be tested without paramiko. The factory is called to create
    each SFTP channel; ``state`` counts what happens to them.
    """

    class FakeSshClient:
        def __init__(self):
            self._is_active = True
            self.channels = []

        def get_transport(self):
            return self

        def is_active(self):
            return self._is_active

        def open_sftp(self):
            sftp = client_factory()
            state["channels"] += 1
            self.channels.append(sftp)
            return sftp

        def close(self):
            self._is_active = False

    class PooledSftpStore(SftpStore):
        def _create_ssh_client(self):
            state["ssh_connections"] += 1
            return FakeSshClient()

    return PooledSftpStore("", "/", connections=connections)


def _make_instrumented_factory(state, op_duration=0.0, flaky_first=False):
    guard = threading.Lock()
    flaky_done = []  # mutable, to allow sharing between factory calls

    def factory():
        if flaky_first and not flaky_done:
            flaky_done.append(True)
            return FlakySftpClient(fail_times=1)
        sftp = FakeSftpClient(STORE)
        orig_open = sftp.open

        def open_(path, mode="r"):
            with guard:
                state["n_open"] += 1
                state["max_open"] = max(state["max_open"], state["n_open"])
            if op_duration:
                time.sleep(op_duration)
            try:
                return orig_open(path, mode)
            finally:
                with guard:
                    state["n_open"] -= 1

        sftp.open = open_
        return sftp

    return factory


def test_sftp_store_single_channel_reused():
    # With connections=1 (the default), all operations use a single channel
    state = {"channels": 0, "ssh_connections": 0, "n_open": 0, "max_open": 0}
    store = _make_pooled_store(
        state, connections=1, client_factory=_make_instrumented_factory(state)
    )
    for _i in range(6):
        assert store.get("foo") == b"hi foo"
    assert state["channels"] == 1
    assert state["ssh_connections"] == 1
    store.close()


def test_sftp_store_parallel_channels():
    # With connections=4, multiple operations are in flight at the same time,
    # and the store never uses more channels than that
    state = {"channels": 0, "ssh_connections": 0, "n_open": 0, "max_open": 0}
    store = _make_pooled_store(
        state,
        connections=4,
        client_factory=_make_instrumented_factory(state, op_duration=0.005),
    )

    def worker():
        for _i in range(15):
            assert store.get("foo") == b"hi foo"

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert state["channels"] <= 4
    assert state["max_open"] >= 2  # Without parallelism this would be 1
    assert state["max_open"] <= 4
    store.close()


def test_sftp_store_broken_channel_replaced():
    # A transient error closes the channel on which it occurred; the next
    # operation uses a new one (or another one from the pool)
    state = {"channels": 0, "ssh_connections": 0, "n_open": 0, "max_open": 0}
    store = _make_pooled_store(
        state,
        connections=2,
        client_factory=_make_instrumented_factory(state, flaky_first=True),
    )

    with pytest.raises(TimeoutError):
        store.get("foo")
    # The broken channel is closed, and the next attempt works
    assert _first_channel(store).closed is True
    assert store.get("foo") == b"hi foo"
    assert store.get("bar") == b"hi bar"
    store.close()


def _first_channel(store):
    # The store's fake SSH client keeps track of the channels that it opened
    return store._client.channels[0]


def test_wrapper_store():
    store = WrapperStoreTestable()
    assert isinstance(store.sub, BaseStore)


# %%%%% ZipStore and ZipDirStore


def test_zip_store_paths():
    # A zip can be given as a path, or as a key in a store
    zip_path = zip_tmp_dir / "store_a.zip"
    zip_path.write_bytes(_zip_bytes(STORE))

    for store in (
        ZipStore(zip_path),
        ZipStore(str(zip_path)),
        ZipStore(LocalStore(zip_tmp_dir), "store_a.zip"),
    ):
        assert store.list() == sorted(STORE.keys())
        assert store.get("foo") == b"hi foo"
        assert store.get_partial_values([("dir2/index", 3, 2), ("foo", 0, None)]) == [
            b"in",
            b"hi foo",
        ]
        assert store.list_dir("/") == ["bar", "dir1/", "dir2/", "foo"]
        assert store.list_prefix("dir2/") == [
            "dir2/index",
            "dir2/sub/bar",
            "dir2/sub/foo",
        ]
        with pytest.raises(FileNotFoundError):
            store.get("doesnotexist")
        with pytest.raises(FileNotFoundError):
            store.get("foo/nonsense")
        assert "zip" in repr(store).lower()
        store.close()

    # Bad usage
    with pytest.raises(TypeError):
        ZipStore(zip_path, "store_a.zip")
    with pytest.raises(TypeError):
        ZipStore(MemoryStore())
    with pytest.raises(FileNotFoundError):
        ZipStore(LocalStore(zip_tmp_dir), "doesnotexist.zip")

    # A file that is not a zip file
    import zipfile as _zipfile

    not_a_zip = zip_tmp_dir / "not_a_zip.zip"
    not_a_zip.write_bytes(b"this is not a zip file")
    with pytest.raises(_zipfile.BadZipFile):
        ZipStore(not_a_zip)


def test_zip_store_over_stores():
    # The zip can live in any readable store, and is read with byte-range
    # requests (via get_partial_values), not by downloading it as a whole
    blob = _zip_bytes(STORE)

    class CountingStore(MemoryStore):
        # Note: partial reads are implemented directly on the dict, like a
        # real remote store would (MemoryStore's default fetches the full key)
        def __init__(self, fields=None):
            self.gets = 0
            self.partial_gets = 0
            super().__init__(fields)

        def _get(self, key):
            self.gets += 1
            return super()._get(key)

        def _get_partial_values(self, key_ranges):
            self.partial_gets += 1
            result = []
            for key, i1, length in key_ranges:
                i2 = None if length is None else i1 + length
                result.append(self._dict[key][i1:i2])
            return result

    # Over a store that has a size() method
    sub = CountingStore({"data.zip": blob})
    store = ZipStore(sub, "data.zip")
    assert store.list() == sorted(STORE.keys())
    assert store.get("dir2/sub/foo") == b"hi foo"
    assert store.get_partial_values([("dir2/index", 3, 2)]) == [b"in"]
    assert sub.gets == 0  # never the whole zip file
    assert sub.partial_gets > 0
    store.close()

    # A store without a size() method is not supported (a clear error,
    # rather than e.g. slowly probing the size)
    class NoSizeStore(MemoryStore):
        size = None  # hide the inherited size() method

    with pytest.raises(TypeError, match="size"):
        ZipStore(NoSizeStore({"data.zip": blob}), "data.zip")

    # Over an SFTP store (fake client), i.e. a zip on a remote server
    sftp = SftpStore("", "/", sftp_client=FakeSftpClient({"data.zip": blob}))
    store3 = ZipStore(sftp, "data.zip")
    assert store3.list() == sorted(STORE.keys())
    assert store3.get("dir2/sub/foo") == b"hi foo"
    assert store3.get_partial_values([("dir2/index", 3, 2)]) == [b"in"]
    store3.close()

    # Size lookups work on the underlying stores too
    assert MemoryStore({"foo": b"hi"}).size("foo") == 2
    assert LocalStore(zip_tmp_dir).size("store_a.zip") == len(blob)
    with pytest.raises(FileNotFoundError):
        LocalStore(zip_tmp_dir).size("doesnotexist")
    assert sftp.size("data.zip") == len(blob)
    with pytest.raises(FileNotFoundError):
        sftp.size("doesnotexist.zip")


def test_zip_store_zip64():
    # More than 65535 entries requires zip64, which zipfile supports
    zip_path = zip_tmp_dir / "store64.zip"
    n = 65_600
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for i in range(n):
            zf.writestr(f"chunks/{i}", b"x")
    store = ZipStore(zip_path)
    assert len(store.list()) == n
    assert store.get("chunks/6599") == b"x"
    assert store.get("chunks/65599") == b"x"
    store.close()


def _zip_dir_fixture(root_folder=None):
    # A small zarr in a directory, and the same zarr zipped into a dir of zips
    zarr_dir = zip_tmp_dir / "zipdir_data" / "dataset.ome.zarr"
    store = LocalStore(zarr_dir.parent)
    ZarrGroup.create(store, "dataset.ome.zarr", attributes={"spam": "ham"})
    ZarrArray.create(
        store, "dataset.ome.zarr/arr", (8, 6), "uint16", chunk_shape=(4, 3)
    )
    data = np.arange(12, dtype="uint16").reshape(4, 3)
    open_zarr(store, "dataset.ome.zarr/arr").set_chunk_now((0, 0), data)

    zip_dir = zip_tmp_dir / "zipdir"
    zip_dir.mkdir(exist_ok=True)
    zip_path = zip_dir / "dataset.ome.zarr.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for p in sorted(zarr_dir.rglob("*")):
            if p.is_file():
                arcname = p.relative_to(zarr_dir).as_posix()
                if root_folder:
                    arcname = f"{root_folder}/{arcname}"
                zf.write(p, arcname)
    return zip_dir, data


@pytest.mark.parametrize("root_folder", [None, "dataset.ome.zarr"])
def test_zip_dir_store(root_folder):
    # A directory of zips, presented as a directory of zarr files. The
    # .zip extension is kept (explicit), and both zips with a root folder
    # and zips without are supported.
    zip_dir, data = _zip_dir_fixture(root_folder)

    store = ZipDirStore(LocalStore(zip_dir))
    group = open_zarr(store, "dataset.ome.zarr.zip")
    assert group.attributes == {"spam": "ham"}
    arr = group["arr"]
    assert arr.shape == (8, 6)
    assert arr.chunk_shape == (4, 3)
    np.testing.assert_array_equal(arr.get_chunk_now((0, 0)), data)
    with pytest.raises(FileNotFoundError):
        store.get("dataset.ome.zarr.zip/doesnotexist")

    # The zip is presented as a directory, not as a file
    assert store.list_dir("/") == ["dataset.ome.zarr.zip/"]
    with pytest.raises(FileNotFoundError):
        store.get("dataset.ome.zarr.zip")  # it is a directory, not a value
    keys = store.list_prefix("dataset.ome.zarr.zip/")
    assert "dataset.ome.zarr.zip/zarr.json" in keys
    assert "dataset.ome.zarr.zip/arr/zarr.json" in keys
    assert store.list_dir("dataset.ome.zarr.zip/") == [
        "dataset.ome.zarr.zip/arr/",
        "dataset.ome.zarr.zip/zarr.json",
    ]
    store.close()


def test_zip_dir_store_mixed_and_nested():
    # Zips mix with plain files/dirs, and can be nested in directories
    zip_dir, _data = _zip_dir_fixture()
    store = ZipDirStore(LocalStore(zip_dir))

    # A plain zarr in the same directory
    plain_dir = zip_dir / "plain.ome.zarr"
    ZarrGroup.create(LocalStore(plain_dir.parent), "plain.ome.zarr")
    ZarrArray.create(
        LocalStore(plain_dir.parent), "plain.ome.zarr/arr", (6, 4), "uint8"
    )

    # A zip nested in a subdirectory
    sub_dir = zip_dir / "sub"
    sub_dir.mkdir(exist_ok=True)
    shutil.copy(zip_dir / "dataset.ome.zarr.zip", sub_dir / "copy.ome.zarr.zip")

    assert [c.name for c in open_zarr(store, "dataset.ome.zarr.zip").children] == [
        "arr"
    ]
    assert open_zarr(store, "plain.ome.zarr")["arr"].shape == (6, 4)
    nested = open_zarr(store, "sub/copy.ome.zarr.zip")
    assert [c.name for c in nested.children] == ["arr"]

    assert sorted(store.list_dir("/")) == sorted(
        [
            "dataset.ome.zarr.zip/",
            "plain.ome.zarr/",
            "sub/",
        ]
    )
    assert store.list_dir("sub/") == ["sub/copy.ome.zarr.zip/"]
    store.close()


def test_zip_dir_store_over_sftp():
    # A directory of zips on a remote server, read via byte-range requests
    zip_dir, data = _zip_dir_fixture()
    blob = (zip_dir / "dataset.ome.zarr.zip").read_bytes()

    sftp_store = SftpStore(
        "", "/", sftp_client=FakeSftpClient({"dataset.ome.zarr.zip": blob})
    )
    store = ZipDirStore(sftp_store)
    group = open_zarr(store, "dataset.ome.zarr.zip")
    np.testing.assert_array_equal(group["arr"].get_chunk_now((0, 0)), data)
    store.close()


# %%%%% More specific tests


def test_retry_store_retries_transient_errors():
    # TimeoutError and ConnectionError are retried until the store succeeds
    flaky = FlakyStore(fail_times=3, fields={"foo": b"hi foo"})
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    assert store.get("foo") == b"hi foo"
    assert flaky.calls["get"] == 4  # 3 failed tries + 1 success

    flaky = FlakyStore(fail_times=2, exc=ConnectionError("flaky store: no connection"))
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    store.set("foo", b"hi foo")
    assert flaky.calls["set"] == 3  # 2 failed tries + 1 success
    assert store.get("foo") == b"hi foo"

    flaky = FlakyStore(fail_times=1, fields=STORE)
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    assert store.list_dir("/") == ["bar", "dir1/", "dir2/", "foo"]
    assert flaky.calls["list_dir"] == 2

    flaky = FlakyStore(fail_times=1, fields=STORE)
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    assert store.list() == sorted(STORE)
    assert flaky.calls["list"] == 2

    flaky = FlakyStore(fail_times=1, fields=STORE)
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    store.erase("foo")
    assert flaky.calls["erase"] == 2
    assert "foo" not in store.list()

    # Partial reads and writes are retried too
    flaky = FlakyStore(fail_times=1, fields={"foo": b"hi foo"})
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    assert store.get_partial_values([("foo", 1, 2)]) == [b"i "]
    assert flaky.calls["get_partial_values"] == 2


def test_retry_store_raises_timeout():
    # When the store keeps failing, a TimeoutError is raised when the
    # total timeout expires
    flaky = FlakyStore(fail_times=1_000_000, fields={"foo": b"hi foo"})
    store = RetryStore(flaky, timeout=0.1, base_sleep=0.001, max_sleep=0.002)

    t0 = time.perf_counter()
    with pytest.raises(TimeoutError) as exc_info:
        store.get("foo")
    dt = time.perf_counter() - t0

    assert 0.09 <= dt < 5
    # It really tried multiple times. The exact count depends on machine
    # load (each sleep can take arbitrarily longer), so the deadline not
    # having expired (asserted above) is the real guarantee.
    assert flaky.calls["get"] > 1
    # The message says what operation failed and how often, and the store's
    # own error is the cause
    assert "get" in str(exc_info.value)
    assert "tries" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, TimeoutError)


def test_retry_store_non_transient_errors():
    # Errors that are not transient are not retried, but raised immediately
    flaky = FlakyStore(fail_times=2, exc=FileNotFoundError("flaky store: gone"))
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    with pytest.raises(FileNotFoundError):
        store.get("foo")
    assert flaky.calls["get"] == 1

    flaky = FlakyStore(fail_times=2, exc=PermissionError("flaky store: denied"))
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)

    with pytest.raises(PermissionError):
        store.get("foo")
    assert flaky.calls["get"] == 1


def test_retry_store_max_attempts():
    # A max number of attempts can be given, so we do not hammer a
    # fast-failing server
    flaky = FlakyStore(fail_times=1_000_000, fields={"foo": b"hi foo"})
    store = RetryStore(
        flaky, timeout=10, max_attempts=3, base_sleep=0.001, max_sleep=0.002
    )

    with pytest.raises(TimeoutError):
        store.get("foo")
    assert flaky.calls["get"] == 3


def test_meta():
    classes = set()
    for name, ob in globals().items():
        if name.endswith("Testable"):
            classes.add(ob)

    assert classes == set(store_classes)


def test_check_key():
    check = lambda key: check_key(None, "test", key)

    # Ok
    for key in ["foo", "x", "x.y", "x.y.z", "foo/bar", "foo/bar/spam/eggs.xyz"]:
        check(key)

    # Not ok because not str
    for key in [b"foo", ("foo",), 42]:
        with pytest.raises(TypeError):
            check(key)

    # Not ok because path sep
    for key in ["/", "/foo", "/foo/bar/spam", "foo/", "foo/bar/spam/"]:
        with pytest.raises(ValueError):
            check(key)

    # Not ok because name part
    for key in [
        "",
        ".",
        "..",
        "...",
        "foo/bar/.",
        "foo/./bar",
        "./foo/bar",
        "foo//bar",
    ]:
        with pytest.raises(ValueError):
            check(key)


def test_check_prefix():
    check = lambda key: check_prefix(None, "test", key)

    # Ok
    for key in ["foo/", "x/", "x.y/", "x.y.z/", "foo/bar/", "foo/bar/spam/eggs.xyz/"]:
        check(key)

    # Not ok because not str
    for key in [b"foo", ("foo",), 42]:
        with pytest.raises(TypeError):
            check(key)

    # Not ok because path sep
    for key in ["/foo", "/foo/bar/spam", "foo", "foo/bar/spam"]:
        with pytest.raises(ValueError):
            check(key)

    # Not ok because name part
    for key in [
        "",
        "./",
        "../",
        ".../",
        "foo/bar/./",
        "foo/./bar/",
        "./foo/bar/",
        "foo//bar/",
    ]:
        with pytest.raises(ValueError):
            check(key)


if __name__ == "__main__":
    setup_module()
    try:
        for func in [test_read, test_list, test_write]:
            for cls in store_classes:
                print(f"{func.__name__}[{cls.__name__}] ... ", end="")
                try:
                    func(cls)
                except pytest.skip.Exception:
                    print("skip")
                else:
                    print("done")
        print("all done")

        test_memory_store()
        test_local_store()
        test_wrapper_store()

        test_meta()
        test_check_key()
        test_check_prefix()

    finally:
        teardown_module()


# %%%%% Partial reads with negative start (suffix reads), and SFTP read pipelining


def test_partial_values_negative_start():
    # Negative start counts from the end of the value, like Python slicing
    store = MemoryStore({"a": b"0123456789"})
    assert store.get_partial_values([("a", -4, 2)]) == [b"67"]
    assert store.get_partial_values([("a", -3, None)]) == [b"789"]
    assert store.get_partial_values([("a", 2, 3), ("a", -2, None)]) == [b"234", b"89"]

    # Same for LocalStore
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(tmp)
        store.set("a", b"0123456789")
        assert store.get_partial_values([("a", -4, 2)]) == [b"67"]
        assert store.get_partial_values([("a", -3, None)]) == [b"789"]
        assert store.get_partial_values([("a", 2, 3), ("a", -2, None)]) == [
            b"234",
            b"89",
        ]


def test_sftp_partial_values_suffix_grouping_prefetch():
    class RecordingSftpFile(FakeSftpFile):
        def __init__(self, *args):
            super().__init__(*args)
            self.prefetch_calls = []
            self.read_calls = []

        def prefetch(self, file_size=None):
            self.prefetch_calls.append(file_size)

        def read(self, length=None):
            self.read_calls.append(length)
            return super().read(length)

    class RecordingSftpClient(FakeSftpClient):
        def __init__(self, fields=None):
            super().__init__(fields)
            self.open_count = 0
            self.files = []

        def open(self, path, mode="r"):
            self.open_count += 1
            f = RecordingSftpFile(self, path, mode)
            self.files.append(f)
            return f

    data = bytes(range(256)) * 1024  # 256 KiB
    fake = RecordingSftpClient({"shard": data})
    store = SftpStore("", "/", sftp_client=fake)

    # Suffix read (negative start): the last 100 bytes, without knowing the size
    assert store.get_partial_values([("shard", -100, 100)]) == [data[-100:]]

    # Ranges on the same key are grouped: the file is opened only once.
    # Ranges larger than one packet (32 kB) are prefetched, pipelining the
    # reads up to the end of the requested range (not the whole file).
    fake.open_count = 0
    fake.files.clear()
    res = store.get_partial_values(
        [("shard", 0, 100000), ("shard", 200000, 40000), ("shard", 5, 10)]
    )
    assert fake.open_count == 1
    assert res == [data[0:100000], data[200000:240000], data[5:15]]
    f = fake.files[0]
    assert f.prefetch_calls == [100000, 240000]  # only the two large ranges
    assert f.read_calls == [100000, 40000, 10]

    # A small range is not prefetched
    fake.files.clear()
    assert store.get_partial_values([("shard", 3, 100)]) == [data[3:103]]
    assert fake.files[0].prefetch_calls == []


# %%%%% ZipDirStore over slow/remote stores: partial reads and listing


class CountingZipDirStore(ZipDirStore):
    """A ZipDirStore that counts get() vs get_partial_values() calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.get_calls = 0
        self.pgv_calls = 0

    def get(self, key):
        self.get_calls += 1
        return super().get(key)

    def get_partial_values(self, key_ranges):
        self.pgv_calls += 1
        return super().get_partial_values(key_ranges)


def _zip_blob_from_store(src_store, src_path, zip_key):
    """Zip the keys under src_path of src_store into one blob."""
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        prefix = src_path + "/"
        for key in sorted(src_store.dict.keys()):
            if key.startswith(prefix):
                zf.writestr(key[len(prefix) :], src_store.dict[key])
    return buf.getvalue()


def test_zipdir_partial_reads_stay_partial():
    # A sharded zarr inside a zip: reading a chunk must use partial reads
    # (get_partial_values), never a full-member get() of the shard
    src = MemoryStore()
    arr = ZarrArray.create(
        src,
        "data.zarr",
        (8, 8),
        "uint16",
        chunk_shape=(2, 2),
        shard_shape=(4, 4),
        fill_value=0,
    )
    data = np.arange(64, dtype="uint16").reshape(8, 8)
    for i in range(4):
        for j in range(4):
            arr.set_chunk_now((i, j), data[2 * i : 2 * i + 2, 2 * j : 2 * j + 2])
    blob = _zip_blob_from_store(src, "data.zarr", "data.zarr.zip")

    store = CountingZipDirStore(MemoryStore({"data.zarr.zip": blob}))
    arr2 = open_zarr(store, "data.zarr.zip")
    assert arr2.is_sharded

    # Metadata reads use get(); chunk reads must use partial reads only
    store.get_calls = store.pgv_calls = 0
    np.testing.assert_array_equal(arr2.get_chunk_now((0, 0)), data[0:2, 0:2])
    assert store.get_calls == 0
    assert store.pgv_calls >= 1  # suffix read of the shard index + chunk range

    store.pgv_calls = 0
    np.testing.assert_array_equal(arr2.get_chunk_now((1, 1)), data[2:4, 2:4])
    assert store.get_calls == 0
    assert store.pgv_calls == 1  # index is cached; only the chunk range is read


def test_zipdir_list_dir_does_not_open_zips():
    # Listing a directory must not open the zip files in it (no size() call)
    src = MemoryStore()
    ZarrGroup.create(src, "data.zarr", attributes={})
    blob = _zip_blob_from_store(src, "data.zarr", "data.zarr.zip")

    class SizeCountingStore(MemoryStore):
        def __init__(self, fields):
            super().__init__(fields)
            self.size_calls = 0

        def size(self, key):
            self.size_calls += 1
            return super().size(key)

    mem = SizeCountingStore({"data.zarr.zip": blob, "plain.txt": b"hi"})
    store = ZipDirStore(mem)

    assert store.list_dir("/") == ["data.zarr.zip/", "plain.txt"]
    assert store.list_dir("sub/") == []
    assert mem.size_calls == 0  # no zip was opened

    # Listing inside the zip opens it once (and caches it)
    assert store.list_dir("data.zarr.zip/") == ["data.zarr.zip/zarr.json"]
    assert mem.size_calls == 1
    assert store.list_dir("data.zarr.zip/") == ["data.zarr.zip/zarr.json"]
    assert mem.size_calls == 1

    # And prefix-listing inside the zip works without listing the sub store
    assert store.list_prefix("data.zarr.zip/") == ["data.zarr.zip/zarr.json"]
    store.close()


def test_wrapper_store_size():
    # WrapperStore forwards size() to the sub store
    store = RetryStore(MemoryStore({"a": b"1234"}), base_sleep=0.001)
    assert store.size("a") == 4
    with pytest.raises(FileNotFoundError):
        store.size("doesnotexist")

    # size() is retried on transient errors
    class FlakySizeStore(FlakyStore):
        def size(self, key):
            self._tick("size")
            return super().size(key)

    flaky = FlakySizeStore(fail_times=2, fields={"a": b"12"})
    store = RetryStore(flaky, base_sleep=0.001, max_sleep=0.002)
    assert store.size("a") == 2
    assert flaky.calls["size"] == 3

    # A wrapper around a store without size() raises AttributeError
    class NoSizeStore(MemoryStore):
        size = None

    store = WrapperStore(NoSizeStore())
    with pytest.raises(AttributeError):
        store.size("a")


def test_zipdir_over_retrystore_over_sftp():
    # The full stack: ZipDirStore(RetryStore(SftpStore(...))) — the zip size
    # and partial reads go through the retrying wrapper
    src = MemoryStore()
    ZarrGroup.create(src, "data.zarr", attributes={"spam": "ham"})
    blob = _zip_blob_from_store(src, "data.zarr", "data.zarr.zip")

    fake = FakeSftpClient({"data.zarr.zip": blob})
    store = ZipDirStore(
        RetryStore(SftpStore("", "/", sftp_client=fake), base_sleep=0.001)
    )
    group = open_zarr(store, "data.zarr.zip")
    assert group.attributes == {"spam": "ham"}
    # Partial read inside the zip returns the right bytes
    full = store.get("data.zarr.zip/zarr.json")
    assert store.get_partial_values([("data.zarr.zip/zarr.json", 0, 2)]) == [full[:2]]
    assert store.get_partial_values([("data.zarr.zip/zarr.json", -4, 4)]) == [full[-4:]]
    store.close()


def test_zipstore_stored_fast_path():
    # Stored (uncompressed) zip members are read as direct ranges of the zip
    # file, without zipfile re-reading the local header on every access
    import io

    class CountingStore(MemoryStore):
        def __init__(self, fields=None):
            super().__init__(fields)
            self.pgv = []

        def _get_partial_values(self, key_ranges):
            self.pgv.extend(key_ranges)
            return super()._get_partial_values(key_ranges)

    stored_data = bytes(range(256)) * 4  # 1 KiB
    deflated_data = b"hello world " * 100
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zi = zipfile.ZipInfo("stored.bin")
        zi.compress_type = zipfile.ZIP_STORED
        zf.writestr(zi, stored_data)
        zf.writestr("deflated.bin", deflated_data)
    blob = buf.getvalue()

    mem = CountingStore({"a.zip": blob})
    store = ZipStore(mem, "a.zip")

    # Partial read of the stored member: one header parse (30 bytes, cached),
    # then a direct range at the entry's data offset
    mem.pgv.clear()
    assert store.get_partial_values([("stored.bin", 10, 20)]) == [stored_data[10:30]]
    header_reads = [r for r in mem.pgv if r[2] == 30]
    data_reads = [r for r in mem.pgv if r[2] != 30]
    assert len(header_reads) == 1 and header_reads[0][0] == "a.zip"
    assert len(data_reads) == 1 and data_reads[0] == (
        "a.zip",
        store._data_start_cache["stored.bin"] + 10,  # data start + range start
        20,
    )

    # The header offset is cached: the next partial read does not re-read it
    mem.pgv.clear()
    assert store.get_partial_values([("stored.bin", 100, 5)]) == [stored_data[100:105]]
    assert mem.pgv == [("a.zip", store._data_start_cache["stored.bin"] + 100, 5)]

    # Full get of the stored member is one direct range (header already cached)
    mem.pgv.clear()
    assert store.get("stored.bin") == stored_data
    assert mem.pgv == [
        ("a.zip", store._data_start_cache["stored.bin"], len(stored_data))
    ]

    # Deflated member still works (via zipfile)
    assert store.get("deflated.bin") == deflated_data

    # Negative start and open-ended length on a stored member
    assert store.get_partial_values([("stored.bin", -10, 10)]) == [stored_data[-10:]]
    assert store.get_partial_values([("stored.bin", 5, None)]) == [stored_data[5:]]

    # Deflated members still use zipfile (and support partial reads)
    assert store.get_partial_values([("deflated.bin", 5, 10)]) == [deflated_data[5:15]]

    # Same via a local zip file path
    zip_path = zip_tmp_dir / "fastpath.zip"
    zip_path.write_bytes(blob)
    store2 = ZipStore(zip_path)
    assert store2.get("stored.bin") == stored_data
    assert store2.get_partial_values([("stored.bin", 10, 20)]) == [stored_data[10:30]]
    store2.close()
    store.close()
