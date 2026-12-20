"""Assemble the Docker build context for the capstone image.

    python -m labs.week_12.build_context --bundle labs/week_12/output/run/bundle --dest build-context

The capstone reuses the Week 10 service and Dockerfile unchanged: the service is generic, and the
model bundle is the only thing that differs between releases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from labs.week_10.image import assemble_context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--dest", required=True)
    args = parser.parse_args()
    print(assemble_context(Path(args.dest), Path(args.bundle)))


if __name__ == "__main__":
    main()
