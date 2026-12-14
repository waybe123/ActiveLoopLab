"""Module entrypoint for ``python -m activelooplab``."""

import sys

from activelooplab.cli import main

if __name__ == "__main__":
    sys.exit(main())
