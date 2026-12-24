"""``python -m exochem ...`` is the same as the ``exochem`` command (useful if a shell alias already uses that name)."""
import sys

from .cli import main

sys.exit(main())
