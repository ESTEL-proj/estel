"""Figures of the public objects of ESTEL (register card LF11; transfer document, Part II, §12.10).

``estel.plot.coefficients(stats, family)`` draws a family of scattering statistics,
``estel.plot.spectrum(stats)`` the power spectrum, and ``estel.plot.nyquist_filter(data)`` what the
pre-filter of a 2D synthesis removes. The first two compare several statistics on one figure, a
target and its synthesis for instance.

Each returns a matplotlib ``Figure`` and never calls ``plt.show()``. matplotlib is an optional
dependency, ``pip install 'estel[plot]'``, imported when a figure is drawn.
"""

from ._coefficients import coefficients
from ._nyquist_filter import nyquist_filter
from ._spectrum import spectrum

__all__ = ["coefficients", "nyquist_filter", "spectrum"]
