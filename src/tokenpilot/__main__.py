"""Entry point for python -m tokenpilot."""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    main(sys.argv[1:])
