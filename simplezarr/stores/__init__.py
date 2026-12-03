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

from .base import BaseStore, ReadableStore, WritableStore, ListableStore
from .local import MemoryStore, LocalStore
from .zip import ZipStore, ZipDirStore
from .sftp import SftpStore
from .wrapper import WrapperStore, SlowStore, RetryStore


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


# More store ideas:
#
# class LoggingStore:
# class S3Store:
# class HttpStore:
