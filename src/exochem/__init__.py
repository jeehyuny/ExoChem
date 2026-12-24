"""ExoChem: 1-D photochemical kinetics + transport model (Python/JAX)."""
import jax

# The chemistry spans >60 orders of magnitude; double precision is mandatory.
jax.config.update("jax_enable_x64", True)

from .config import Config  # noqa: E402

__all__ = ["Config"]
__version__ = "0.1.0"
