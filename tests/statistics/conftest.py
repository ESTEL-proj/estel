"""Backend-specific test modules of the statistics run only in their own backend's run.

``test_arrays_torch.py`` names PyTorch (its inference tensors and ``FakeTensor``): it is
collected only when ``ESTEL_TEST_BACKEND`` is ``torch``, so that the JAX job, which has no
PyTorch installed, never imports it, as ``tests/backend/conftest.py`` does for ``test_torch.py``.
"""

from __future__ import annotations

from tests._backends import backend_name

collect_ignore = [] if backend_name() == "torch" else ["test_arrays_torch.py"]
