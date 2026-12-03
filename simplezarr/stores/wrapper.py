from __future__ import annotations

import random
import time

from .base import ReadableStore, WritableStore, ListableStore

List = list  # for typing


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
