"""Syntheses: fields whose statistics match a target (transfer document, Part II, §12.9; maths.md
section 5; task T6.1).

``_api.py`` holds ``synthesize_from_maps``, ``synthesize_from_stats`` and ``SynthesisResult``,
exported by ``estel``, and the driver of L-BFGS between checkpoints; ``_init.py`` the
standardisation of the target, the Gaussian start and the filter of the preconditioning
(M-SYN-PRECOND), the Nyquist pre-filter being the hook ``Data._nyquist_filter``; ``_loss.py``
the loss on the running field; ``_checkpoints.py`` the checkpoint files. In 1.0.0 the fields
are without missing values (LF47), on the PyTorch backend (LF1): periodic 2D fields, and
full-sky HEALPix fields without the pre-filter and without the spectrum (maths.md OP-77).
"""
