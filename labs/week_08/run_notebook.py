"""Run a Databricks source-format notebook on this machine: ``python -m labs.week_08.run_notebook <file>``."""

from __future__ import annotations

import sys

from labs.week_08.dbx import run_notebook_source


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m labs.week_08.run_notebook <notebook.py>")
    run_notebook_source(sys.argv[1])


if __name__ == "__main__":
    main()
