"""An in-memory stand-in for rocks_shim with packed24 merge semantics.

Databases live in a process-wide registry keyed by path, so a test can open
the same "database" several times. Forked workers inherit a copy (reads
only); the parent's writes stay in the parent, which is what the engine
needs. Install with ``monkeypatch.setattr(api, "rs", fake_rocks)``.
"""
from __future__ import annotations

import builtins

import bisect
import json
import os

from ngramprep.ngram_acquire.worker import merge_packed_records

_REGISTRY: dict = {}


class _Iterator:
    def __init__(self, db):
        self._keys = sorted(db.data)
        self._db = db
        self._i = 0

    def seek(self, lower):
        self._i = bisect.bisect_left(self._keys, lower)

    def valid(self):
        return self._i < len(self._keys)

    def key(self):
        return self._keys[self._i]

    def value(self):
        return self._db.data[self._keys[self._i]]

    def next(self):
        self._i += 1


class _Batch:
    def __init__(self, db):
        self.db = db
        self.ops = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            for op, k, v in self.ops:
                self.db._apply(op, k, v)
        return False

    def put(self, k, v):
        self.ops.append(("put", bytes(k), bytes(v)))

    def merge(self, k, v):
        self.ops.append(("merge", bytes(k), bytes(v)))

    def merge_batch(self, items):
        for k, v in items:
            self.ops.append(("merge", bytes(k), bytes(v)))

    def delete(self, k):
        self.ops.append(("delete", bytes(k), None))


class DB:
    def __init__(self, path):
        self.path = path
        self.data = {}
        self.flushes = 0
        self.compactions = 0
        self.closed = False

    pending = 0          # writes not yet flushed (the memtable)

    def _apply(self, op, k, v):
        self.pending += 1
        if op == "delete":
            self.data.pop(k, None)
        elif op == "put" or k not in self.data:
            self.data[k] = v
        else:
            self.data[k] = merge_packed_records(self.data[k], v)

    def iterator(self, fill_cache=True, readahead_size=0):
        self.last_iterator_opts = (fill_cache, readahead_size)
        return _Iterator(self)

    def get(self, k):
        return self.data.get(bytes(k))

    def delete(self, k):
        self.data.pop(bytes(k), None)

    def write_batch(self, disable_wal=False, sync=False):
        return _Batch(self)

    # Files in level 0: one per flush or ingested file since the last
    # compaction. A database a test fills by hand and never flushes has
    # none, like a finished one; an acquisition or filter run that stops
    # before compacting leaves them, as the real store does.
    level0 = 0

    def finalize_bulk(self):
        self.flushes += 1
        if self.pending:                 # flushing an empty memtable writes no file
            self.level0 += 1
        self.pending = 0

    def compact_all(self):
        self.compactions += 1
        self.level0 = 0
        self.pending = 0

    def ingest(self, paths, move=True, write_global_seqno=False):
        import os
        import pickle
        self.ingests = getattr(self, "ingests", 0) + 1                      # calls
        self.ingested_files = getattr(self, "ingested_files", 0) + len(paths)
        self.level0 += len(paths)
        for p in paths:
            with builtins.open(p, "rb") as fh:
                _compression, entries = pickle.load(fh)
            for kind, k, v in entries:
                self._apply(kind, k, v)
            if move:
                os.remove(p)

    # rocks-shim's scan profile loads no file statistics, and RocksDB then
    # estimates 0 keys; a test sets this to make the fake do the same.
    scan_profile_hides_key_count = False
    last_profile = ""

    def get_property(self, name):
        if (name == "rocksdb.estimate-num-keys" and self.scan_profile_hides_key_count
                and str(self.last_profile).startswith("scan")):
            return "0"
        if name == "rocksdb.total-sst-files-size":
            return str(sum(len(k) + len(v) for k, v in self.data.items()))
        if name == "rocksdb.num-files-at-level0":
            return str(self.level0)
        if name.startswith("rocksdb.num-files-at-level"):
            # a compaction leaves everything in the last level; nothing else
            # puts files below level 0 in the fake
            last = name.endswith("level6")
            return str(1 if last and self.data and self.compactions else 0)
        if name == "rocksdb.num-entries-active-mem-table":
            return str(self.pending)
        if name == "rocksdb.num-entries-imm-mem-tables":
            return "0"
        return str(len(self.data))        # estimate-num-keys: exact for the fake

    # SST metadata as rocks-shim 0.6 reports it: the fake pretends the sorted
    # keys were flushed into files of `file_keys` entries each.
    file_keys = 100

    def live_files(self):
        keys = sorted(self.data)
        files = []
        for i in range(0, len(keys), self.file_keys):
            chunk = keys[i:i + self.file_keys]
            size = sum(len(k) + len(self.data[k]) for k in chunk)
            files.append((chunk[0], chunk[-1], size, 1))
        return files

    def close(self):
        self.closed = True


class SstFileWriter:
    """Writes a 'file' that the fake DB can ingest: a pickled list of
    (kind, key, value) entries, kind 'put' or 'merge', in sorted key order."""

    def __init__(self, *, compression="none", compression_level=3):
        if compression not in ("none", "lz4", "zstd"):
            raise ValueError(f"Unknown compression: {compression}")
        self.compression = compression
        self.path = None
        self.entries = []

    def open(self, path):
        self.path = path

    def put(self, k, v):
        self._add("put", k, v)

    def merge(self, k, v):
        self._add("merge", k, v)

    def _add(self, kind, k, v):
        if self.entries and bytes(k) <= self.entries[-1][1]:
            raise RuntimeError("keys must be added in increasing order")
        self.entries.append((kind, bytes(k), bytes(v)))

    def finish(self):
        import pickle
        with builtins.open(self.path, "wb") as fh:
            pickle.dump((self.compression, self.entries), fh)

    def file_size(self):
        import os
        return os.path.getsize(self.path) if self.path else 0


def merge_sst_files(parts, out, *, merge_operator, compression="zstd", compression_level=3):
    """rocks-shim 0.9: merge sorted parts into one file, summing keys shared
    by parts with the packed24 operator. Parts are left in place."""
    import pickle
    from ngramprep.ngram_acquire.worker import merge_packed_records
    merged = {}
    for part in parts:
        with builtins.open(part, "rb") as fh:
            _c, entries = pickle.load(fh)
        for kind, k, v in entries:
            if k in merged:
                if merge_operator == "none":
                    raise RuntimeError("key present in more than one part with merge_operator 'none'")
                merged[k] = merge_packed_records(merged[k], v)
            else:
                merged[k] = v
    w = SstFileWriter(compression=compression)
    w.open(out)
    for k in sorted(merged):
        w.merge(k, merged[k])
    w.finish()
    return len(merged)


def open(path, mode="rw", profile="", create_if_missing=False, **_):
    path = str(path)
    if path not in _REGISTRY or not os.path.isdir(path):   # removed on disk = gone
        if not create_if_missing and mode == "r":
            raise FileNotFoundError(path)
        _REGISTRY[path] = DB(path)
        os.makedirs(path, exist_ok=True)     # so Path(...).exists() behaves
    _REGISTRY[path].last_profile = profile
    return _REGISTRY[path]


def reset():
    _REGISTRY.clear()


def dump(path):
    """All data keys (no bookkeeping) as a dict, for comparisons."""
    db = _REGISTRY[str(path)]
    return {k: v for k, v in db.data.items() if not k.startswith(b"__")}


def markers(path):
    db = _REGISTRY[str(path)]
    return {k.decode(): json.loads(v) for k, v in db.data.items() if k.startswith(b"__rangemap__/unit/")}
