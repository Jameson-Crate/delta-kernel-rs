"""Append to a temporary copy of a local Delta table."""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import pyarrow as pa

from delta_kernel import Snapshot


def main():
    source = Path(__file__).resolve().parents[1] / "kernel/tests/data/table-without-dv-small"
    with TemporaryDirectory() as tmp:
        table = copytree(source, Path(tmp) / "table")
        snapshot = Snapshot(table)
        print(snapshot.version, snapshot.schema)

        txn = snapshot.transaction()
        txn.append(pa.record_batch([[101, 102]], schema=snapshot.schema))
        version = txn.commit()

        updated = Snapshot(table, version=version)
        for batch in updated.scan(columns=["value"]).execute():
            print(batch.to_pydict())


if __name__ == "__main__":
    main()
