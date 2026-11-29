#!/usr/bin/env python3
"""Shortcut entry point — equivalent to ``python -m app``."""

from app.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
