"""Spectra: the bricks of the power spectrum of 1D and 2D data (transfer document, Part II, §12.8;
maths.md §1.9, §1.19, §2.7; tasks T4.1, T4.6, LF10, LF49).

``_bins.py`` holds the log-Gaussian bins, their normalisation, the borders of the non-periodic
estimators and the Bessel function J₀ they need, built once in NumPy with the plan;
``_estimators.py`` the description of the spectrum in the plan of ``STOperator``
(``SpectrumEstimatorPlanCartesian``, ``build_spectrum_plan_cartesian``), its filters, and the
four estimators of STL v1.6.0 and the automatic choice, on the L0 primitives. ``STOperator``
computes its spectrum with them (``compute_PS``, ``n_bins``, ``Jmin``, ``spectrum_method``; task
T4.6), over the band of its J. The bricks are written once for every Cartesian grid, whose
frequencies come from the hook ``_spectrum_grids`` of the data class; only the border of a bin is of
one number of axes, a Hankel transform in 2D and a cosine sum in 1D (reference, §2.3.1, §2.4.1).
Nothing here imports from ``estel.scattering``.
"""
