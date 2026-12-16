from pathlib import Path

import pyarrow as pa
import pytest

from delta_kernel import KernelError, Snapshot

DATA = Path(__file__).resolve().parents[2] / "kernel/tests/data"
TABLE = DATA / "basic_partitioned"


def test_scan_lifetime_and_deletion_vectors():
    scan = Snapshot(DATA / "table-with-dv-small").scan()
    first, second = scan.execute(), scan.execute()
    del scan
    for stream in (first, second):
        assert sum(batch.num_rows for batch in stream) == 8
        assert list(stream) == []


def test_multiple_batches():
    snapshot = Snapshot(TABLE)
    batches = list(snapshot.scan().execute())
    assert len(batches) > 1
    assert all(batch.schema == snapshot.schema for batch in batches)


def test_projection():
    snapshot = Snapshot(TABLE)
    names = ["number", "letter"]
    batch = next(snapshot.scan(columns=names).execute())
    assert batch.schema.names == names
    with pytest.raises(KernelError):
        snapshot.scan(["missing"])


def test_schema():
    assert Snapshot(TABLE).schema == pa.schema([
        ("letter", pa.string()), ("number", pa.int64()), ("a_float", pa.float64())
    ])


def test_snapshot():
    current = Snapshot(TABLE)
    assert current.version == 1
    assert current.partition_columns == ["letter"]
    assert current.table_root == TABLE.as_uri() + "/"
    assert Snapshot(current.table_root, version=0).version == 0


def test_invalid_location_or_version(tmp_path):
    with pytest.raises(KernelError):
        Snapshot(tmp_path)
    with pytest.raises(KernelError):
        Snapshot(TABLE, version=100)
    with pytest.raises(ValueError):
        Snapshot("s3://bucket/table")
