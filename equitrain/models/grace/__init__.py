"""Native GRACE models (Academic Software Licence; see LICENSE.md).

Backends are imported lazily so JAX-only installations do not require Torch.
"""

from .config import Grace2LConfig, GraceConfig

__all__ = [
    'Grace1L',
    'Grace2L',
    'Grace2LConfig',
    'GraceConfig',
    'JaxGrace1L',
    'JaxGrace2L',
]


def __getattr__(name):
    if name == 'Grace1L':
        from .model import Grace1L

        return Grace1L
    if name == 'Grace2L':
        from .model import Grace2L

        return Grace2L
    if name == 'JaxGrace1L':
        from .jax_model import JaxGrace1L

        return JaxGrace1L
    if name == 'JaxGrace2L':
        from .jax_model import JaxGrace2L

        return JaxGrace2L
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
