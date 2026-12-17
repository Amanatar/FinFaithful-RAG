"""Allow running `python -m finfaithful` directly."""

from finfaithful.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
