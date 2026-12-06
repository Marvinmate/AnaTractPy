"""AnaTractPy: diffusion MRI and streamline processing in Python."""

__version__ = "0.7.0.dev0"


def load(path, *, lazy=True):
    """Load a TCK or TRK tractogram."""
    from .api.tractogram import load as _load
    return _load(path, lazy=lazy)

