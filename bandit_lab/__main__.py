"""Allow ``python3 -m bandit_lab`` as an alias for the ``bandit-lab`` CLI."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
