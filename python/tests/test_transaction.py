import shutil
from pathlib import Path

import pyarrow as pa
import pytest

from delta_kernel import CommitConflictError, KernelError, RetryableCommitError, Snapshot

DATA = Path(__file__).resolve().parents[2] / "kernel/tests/data"


@pytest.fixture
def table(tmp_path):
    return shutil.copytree(DATA / "table-without-dv-small", tmp_path / "table")


def values(snapshot):
    return sorted(v for batch in snapshot.scan().execute() for v in batch[0].to_pylist())


def test_append(table):
    # GIVEN: a snapshot that predates both appends.
    original = Snapshot(table)
    before = values(original)
    txn = original.transaction()

    # WHEN: two files are committed together.
    for value in [101, 102]:
        txn.append(pa.record_batch({"value": [value]}))
    assert values(Snapshot(table)) == before
    assert txn.commit() == 1

    # THEN: only new readers observe the appended rows.
    assert values(original) == values(Snapshot(table, version=0)) == before
    assert values(Snapshot(table)) == sorted(before + [101, 102])
    with pytest.raises(RuntimeError):
        txn.commit()


def test_conflict(table):
    # GIVEN: two writers targeting the same version.
    snapshot = Snapshot(table)
    first, second = snapshot.transaction(), snapshot.transaction()
    first.append(pa.record_batch({"value": [111]}))
    batch = pa.record_batch({"value": [222]})
    second.append(batch)

    # WHEN: the first writer wins.
    assert first.commit() == 1
    with pytest.raises(CommitConflictError, match="version 1"):
        second.commit()

    # THEN: the loser cannot retry or append, and its file stays invisible.
    with pytest.raises(RuntimeError):
        second.append(batch)
    with pytest.raises(RuntimeError):
        second.commit()
    assert values(Snapshot(table)) == sorted(values(snapshot) + [111])
    assert issubclass(CommitConflictError, KernelError)
    assert issubclass(RetryableCommitError, KernelError)


def test_reject_invalid_writes(table):
    txn = Snapshot(table).transaction()
    files = set(table.rglob("*.parquet"))
    with pytest.raises(ValueError, match="Expected fields"):
        txn.append(pa.record_batch({"value": ["invalid"]}))
    assert set(table.rglob("*.parquet")) == files
    with pytest.raises(ValueError, match="Partitioned"):
        Snapshot(DATA / "basic_partitioned").transaction()
