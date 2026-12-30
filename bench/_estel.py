"""A benchmark case in ESTEL (task T2.11, issue #89): the forward pass and the gradient of the
loss, on the backend the process selected."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

import estel
from bench._cases import FAMILIES, Inputs
from estel.backend._registry import current_backend


def configure(backend: str, dtype: str, device: str, threads: int) -> dict[str, str]:
    """Select the backend, the dtype, the device and the number of threads of this process, and
    return the versions of the libraries that compute."""
    estel.set_backend(backend)
    estel.set_default_dtype(dtype)  # type: ignore[arg-type]
    estel.set_default_device(device)
    if backend == "torch":
        import torch

        torch.set_num_threads(threads)
        return {"torch": torch.__version__}
    import jax

    # JAX's CPU thread pool has no setting of its own: the times measured on JAX are not at a
    # fixed number of threads.
    return {"jax": jax.__version__}


BLOCKS = {"2D": estel.Data2D, "1D": estel.Data1D}


def _data(inputs: Inputs, field: NDArray[Any]) -> estel.Data:
    """The data of a case: ``Data2D``, the ``DataTensorProd`` of its blocks (task T3.2), a
    ``DataHealpix`` full sky (task T5.7), or ``Data1D`` (LF62)."""
    case = inputs.case
    if case.tensor_prod:
        blocks = [BLOCKS[name] for name in case.blocks]
        return estel.DataTensorProd(field, blocks, inputs.mask, pbc=list(cast(Any, case.pbc)))
    if case.healpix:
        return estel.DataHealpix(field, mask=inputs.mask)
    if case.one_d:
        return estel.Data1D(field, mask=inputs.mask, pbc=bool(case.pbc))
    return estel.Data2D(field, mask=inputs.mask, pbc=bool(case.pbc))


class Run:
    """The operator, the data and the loss of a case, built once; the two measured calls."""

    def __init__(self, inputs: Inputs, built: Callable[[], None] | None = None) -> None:
        """``built``, if given, is called once the operator is built (the peak memory of the
        build); the construction of the operator is timed in ``build_seconds``."""
        case = inputs.case
        self._backend = current_backend()
        self.data = _data(inputs, inputs.field)
        with warnings.catch_warnings():
            # OP-3 and OP-13: a non-periodic case at a large J has coarse means without a valid
            # pixel, which STL returns as NaN and ESTEL leaves out; the check against STL
            # compares their positions. OP-34 for a tensor product.
            warnings.simplefilter("ignore", UserWarning)
            self.operator: Any
            J, L = cast(Any, case.J), cast(Any, case.L)  # noqa: N806 (maths.md notation)
            start = time.perf_counter()
            if case.tensor_prod and case.defaults:
                # The default path of a tensor product (LF62): the standardisation on. Without
                # the spectrum, on by default since LF10: the oracle of the benchmark, that
                # of tools/make_reference.py, does not compute it for tensor products.
                self.operator = estel.STOperatorTensorProd(
                    self.data, list(J), list(L), compute_PS=False
                )
            elif case.tensor_prod:
                self.operator = estel.STOperatorTensorProd(
                    self.data, list(J), list(L), standardize=False, compute_PS=False
                )
            elif case.defaults:
                # The default path (P2B-04): the standardisation on and, on 1D and 2D data, the
                # power spectrum (compute_PS=None: the default of the geometry).
                self.operator = estel.STOperator(self.data, J, L)
            else:
                self.operator = estel.STOperator(
                    self.data, J, L, standardize=False, compute_PS=False
                )
            self.build_seconds = time.perf_counter() - start
        if built is not None:
            built()
        self._case = case
        self._norm = "self" if case.defaults else "none"
        self._families = FAMILIES + (("PS",) if case.spectrum else ())
        if case.spectrum:
            method = self.operator.plan.spectrum.method
            if method != case.spectrum_method:
                raise ValueError(
                    f"case {case.name!r}: STOperator chose the estimator {method!r} for the "
                    f"power spectrum, not {case.spectrum_method!r} as bench/cases.toml says, "
                    "so the case no longer times the path it was added for: check the automatic "
                    "choice of the estimator (maths.md §1.9), or add a case for the new one."
                )
        target_data = _data(inputs, inputs.target_field)
        # The first call of the operator: on JAX it compiles the loop (task T2.13).
        start = time.perf_counter()
        first = self._done(self._apply(target_data))
        self.first_apply_seconds = time.perf_counter() - start
        target = self._backend.stop_gradient(first.to_vector())
        xp = self._backend.xp
        apply, data = self._apply, self.data

        def loss(array: Any) -> Any:
            vector = apply(data.with_array(array)).to_vector()
            return xp.sum((vector - target) ** 2)

        self._value_and_grad = self._backend.value_and_grad(loss)

    def _apply(self, data: estel.Data) -> Any:
        """``STOperator.apply`` with the normalisation of the case. With ``norm="self"`` each
        call after the first replaces the reference the operator holds, with a warning (maths.md
        M-NORM): expected here, so not shown."""
        if self._norm == "none":
            return self.operator.apply(data, norm="none")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"STOperator(TensorProd)?\.apply: norm=",
                category=UserWarning,
            )
            return self.operator.apply(data, norm=self._norm)

    def forward(self) -> Any:
        """``STOperator.apply`` on the field: the statistics."""
        return self._done(self._apply(self.data))

    def gradient(self) -> Any:
        """The loss ``||to_vector(S(x)) - t||²`` and its gradient with respect to the field."""
        return self._done(self._value_and_grad(self.data.array))

    def synthesis(self) -> tuple[dict[str, Any], NDArray[Any] | None]:
        """The synthesis of a case with ``synthesis_iterations`` (LF62, task 2):
        ``estel.synthesize_from_maps`` from the field of the case, that ``max_iter``, the
        start drawn with the case's ``seed``, its J, every other setting at its default. Returns its
        measurements, among them the time per iteration and per evaluation of the loss (the time
        of the whole call, the operator and the target's statistics included, over their number),
        and the loss after each iteration. On a backend without L-BFGS (JAX until LF1) nothing is
        run, and the measurements say why (``synthesis``)."""
        case = self._case
        if "lbfgs" in getattr(self._backend, "not_provided", frozenset()):
            why = (
                f"not measured: the {self._backend.name} backend has no L-BFGS yet (LF1); "
                "syntheses run on the torch backend"
            )
            return {"synthesis": why}, None
        start = time.perf_counter()
        result = estel.synthesize_from_maps(
            self.data,
            max_iter=case.synthesis_iterations,
            seed=case.seed,
            st_kwargs={"J": case.J},
        )
        self._done(result.field)
        seconds = time.perf_counter() - start
        losses = result.losses
        measurements = {
            "synthesis": "measured",
            "synthesis_seconds": seconds,
            "synthesis_iterations": result.n_iter,
            "synthesis_evaluations": result.n_evals,
            "synthesis_seconds_per_iteration": seconds / max(result.n_iter, 1),
            "synthesis_seconds_per_evaluation": seconds / max(result.n_evals, 1),
            "synthesis_first_loss": float(losses[0]) if losses.size else None,
            "synthesis_final_loss": float(losses[-1]) if losses.size else None,
            "synthesis_converged": result.converged,
            "synthesis_history_size": result.manifest.get("history_size"),
        }
        return measurements, np.asarray(losses, dtype=np.float64)

    def _done(self, result: Any) -> Any:
        if self._backend.name == "jax":
            import jax

            # JAX may return before the computation ends.
            jax.block_until_ready(result)  # type: ignore[no-untyped-call]
        return result

    def arrays(self, statistics: Any, loss_and_gradient: Any) -> dict[str, NDArray[Any]]:
        """The results of the two calls as NumPy arrays: each family in STL's full-grid shape,
        the flat vector, the loss and its gradient. On the default path, also what the
        normalisation by its own reference hides (maths.md M-NORM), without normalisation, computed
        here, outside the timed calls: ``PS_raw``, the power spectrum, 1 at every bin with one
        channel once normalised; and, on data without a spectrum, ``var_raw`` and ``S2_raw``,
        which are 1 likewise, so that a wrong standardisation shows."""
        to_numpy = self._backend.to_numpy
        out = {family: to_numpy(statistics.full_grid(family)) for family in self._families}
        if self._norm == "self":
            # norm="none" leaves the reference the operator holds as it is.
            raw = self.operator.apply(self.data, norm="none")
            for family in self._case.raw_families:
                out[f"{family}_raw"] = to_numpy(raw.full_grid(family))
        out["vector"] = to_numpy(statistics.to_vector())
        loss, gradient = loss_and_gradient
        out["loss"] = np.asarray(to_numpy(loss))
        out["gradient"] = to_numpy(gradient)
        return out
