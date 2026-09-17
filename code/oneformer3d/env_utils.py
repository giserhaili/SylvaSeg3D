"""Helpers for reading ``FF3D_*`` runtime configuration from the environment.

Inference/diagnostics behaviour in SylvaSeg3D is toggled through a set of
``FF3D_*`` environment variables that were previously parsed inline in several
modules (``oneformer3d``, ``qps_diagnostics``, ``disc_ffn``). The functions
here centralise that parsing so the ``'1'``/``'0'`` flag conventions and the
typed defaults live in one place.
"""
import os

_TRUE_VALUES = frozenset({'1', 'true', 'yes', 'on'})
_FALSE_VALUES = frozenset({'0', 'false', 'no', 'off', ''})


def env_flag(name, default=False):
    """Read a boolean toggle from ``os.environ``.

    Mirrors the ``os.environ.get(name, ...) == '1'`` / ``!= '0'`` idioms used
    across the codebase: recognised true values are ``1/true/yes/on`` and
    recognised false values are ``0/false/no/off`` (and the empty string).
    Unset or unrecognised values fall back to ``default``.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return default


def env_float(name, default):
    """Read ``name`` from ``os.environ`` and coerce it to ``float``."""
    raw = os.environ.get(name)
    return float(raw) if raw is not None else float(default)


def env_int(name, default):
    """Read ``name`` from ``os.environ`` and coerce it to ``int``."""
    raw = os.environ.get(name)
    return int(raw) if raw is not None else int(default)


def env_str(name, default=''):
    """Read ``name`` from ``os.environ`` as a string with ``default``."""
    return os.environ.get(name, default)
