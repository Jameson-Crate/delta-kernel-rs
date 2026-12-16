# Delta Kernel for Python

Read local Delta tables and append PyArrow record batches using Kernel's default Rust engine.
From the repository root with Rust and Python 3.10 or newer installed:

```sh
cd python
python -m venv .venv
source .venv/bin/activate
python -m pip install . pytest
python example.py
python -m pytest
```

[The example](example.py) writes to a temporary copy of a repository fixture.
For development, install `maturin` in the virtual environment and run `maturin develop --locked`
after changing Rust code.

`Snapshot(path, version=None)` accepts a local path or file URL. It stays at the version it
opened. Call `Snapshot(path)` again to see later commits. `snapshot.scan(columns=None)` selects
top-level columns in order. Each `execute()` returns a new iterator over PyArrow record batches.

Use `snapshot.transaction()` on an existing unpartitioned table. Each `append(batch)` writes
a file immediately. Use `snapshot.schema` for the batch fields. `commit()` publishes the files
together and returns the new version. Abandoned or failed transactions can leave unreferenced
files behind.

A commit attempt consumes the transaction, even on failure. Catch `CommitConflictError` for a
competing commit or `RetryableCommitError` for a retryable I/O failure. Both inherit from
`KernelError`. The bindings never retry. Check the table state before attempting another write
to avoid duplicate data.
