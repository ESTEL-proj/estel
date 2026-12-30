"""tools/check_layers.py fails on class-name tests, ``__class__`` writes, in-place updates,
contractions outside the L0 primitive ``matmul`` in L1 and L2, and geometry hooks used outside
``estel.wavelets`` and ``estel.data``."""

from __future__ import annotations

from pathlib import Path

import pytest

import check_layers

from .conftest import REPO, run_main, run_tool, write

CLEAN = '''
"""Functional L2 code: compute, collect, assemble."""


def level(x, plan, xp):
    values = [xp.mean(x * w) for w in plan.weights]
    y = xp.stack(values, axis=-1)
    y = y + 1
    first = y[0]
    table = {j: first for j in plan.scales}
    obj = type(x)
    name = type(x).__name__
    kind = x.__class__
    total = 0
    total += 1
    x.__init_subclass__()
    data = x.downsample(inplace=False)
    return y, table, obj, name, kind, total, data
'''


def fake_repo(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    write(
        tmp_path,
        {
            "src/estel/__init__.py": "",
            "src/estel/scattering/_loop.py": CLEAN,
            "src/estel/backend/torch/_ops.py": "def add(x, y):\n    return x.add_(y)\n",
            **(files or {}),
        },
    )
    return tmp_path


def check(root: Path, *, script: bool = False) -> tuple[int, str, str]:
    """The tool on ``root``, called in this process (``run_main``); with ``script``, run as
    CI runs it, which a case that passes and one that fails do."""
    args = ("--root", str(root))
    result = run_tool("check_layers.py", *args) if script else run_main(check_layers.main, *args)
    return result.returncode, result.stdout, result.stderr


def test_repository_passes() -> None:
    code, out, err = check(REPO, script=True)
    assert code == 0, err
    assert "check_layers: OK" in out


def test_clean_repository_passes(tmp_path: Path) -> None:
    code, _, err = check(fake_repo(tmp_path))
    assert code == 0, err


def test_wavelets_and_data_may_use_the_geometry_hooks(tmp_path: Path) -> None:
    """Reference, §2.3: the wavelet operators, whose root is ``WaveletOperator``, call the hooks of
    filtering and downsampling, and the data classes define them and dispatch to those of their
    blocks."""
    hooks = "def f(data, x, t, w):\n    return data._conv(x, t, 0), data._downsample(x, w, 0)\n"
    files = {"src/estel/wavelets/_operator.py": hooks, "src/estel/data/_tensor_prod.py": hooks}
    code, _, err = check(fake_repo(tmp_path, files))
    assert code == 0, err


@pytest.mark.parametrize(
    ("path", "source", "message"),
    [
        pytest.param(
            "src/estel/data/_base.py",
            "ok = type(x).__name__ == 'STL_2D_Kernel_Torch'\n",
            "compares a class name as a string (`type(x).__name__`)",
            id="type-name-eq",
        ),
        pytest.param(
            "src/estel/backend/_registry.py",
            "ok = 'Tensor' != type(x).__name__\n",
            "Use `isinstance(x, Cls)`",
            id="type-name-ne-outside-l1-l2",
        ),
        pytest.param(
            "src/estel/_spec/cartesian.py",
            "ok = x.__class__.__name__ in ('A', 'B')\n",
            "compares a class name as a string (`x.__class__.__name__`)",
            id="class-name-in-oracle",
        ),
        pytest.param(
            "src/estel/data/tensor_prod.py",
            "self.__class__ = Block\n",
            "assigns to `__class__`",
            id="class-assign",
        ),
        pytest.param(
            "src/estel/engines/_python.py",
            "obj.__class__, y = Block, 1\n",
            "Compose instead",
            id="class-assign-tuple-outside-l1-l2",
        ),
        pytest.param(
            "src/estel/__init__.py",
            "setattr(obj, '__class__', Block)\n",
            "assigns to `__class__`",
            id="class-setattr",
        ),
        pytest.param(
            "src/estel/data/_base.py",
            "object.__setattr__(obj, '__class__', Block)\n",
            "assigns to `__class__`",
            id="class-object-setattr",
        ),
        pytest.param(
            "src/estel/scattering/_loop.py",
            "s4[:, :, j1] = cov(u1, u2)\n",
            "writes into an array in place (`s4[...] = ...`)",
            id="subscript-assign",
        ),
        pytest.param(
            "src/estel/statistics/_reduce.py",
            "a, b[0] = 1, 2\n",
            "writes into an array in place (`b[...] = ...`)",
            id="subscript-assign-in-tuple",
        ),
        pytest.param(
            "src/estel/functional/_scattering.py",
            "out: Array = x\nout[mask] = 0\n",
            "collect them in a list and `stack` them",
            id="subscript-assign-l2-functional",
        ),
        pytest.param(
            "src/estel/functional.py",
            "for x[0] in range(3):\n    pass\n",
            "writes into an array in place (`x[...] = ...`)",
            id="subscript-for-target-module-layer",
        ),
        pytest.param(
            "src/estel/wavelets/_kernels.py",
            "kernel[..., 0] += shift\n",
            "updates an array in place (`kernel[...] += ...`)",
            id="subscript-augassign",
        ),
        pytest.param(
            "src/estel/synthesis/_driver.py",
            "xp.add(a, b, out=a)\n",
            "passes `out=` to `xp.add`",
            id="out-keyword",
        ),
        pytest.param(
            "src/estel/data/cartesian.py",
            "x.add_(y)\n",
            "calls `.add_()`, an in-place method",
            id="inplace-method",
        ),
        pytest.param(
            "src/estel/synthesis/_driver.py",
            "x.detach().requires_grad_(True)\n",
            "calls `.requires_grad_()`",
            id="inplace-method-chained",
        ),
        pytest.param(
            "src/estel/data/_base.py",
            "data.downsample(inplace=True)\n",
            "passes `inplace=True` to `data.downsample`",
            id="inplace-keyword",
        ),
        pytest.param(
            "src/estel/data/_base.py",
            "data.downsample(inplace=flag)\n",
            "passes `inplace=flag`",
            id="inplace-keyword-variable",
        ),
        pytest.param(
            "src/estel/scattering/_loop.py",
            "def f(:\n",
            "cannot be parsed",
            id="syntax-error",
        ),
        pytest.param(
            "src/estel/spectra/_estimators.py",
            "y = xp.matmul(a, b)\n",
            "uses `xp.matmul`, a contraction outside the L0 primitive `matmul`",
            id="contraction-xp-matmul-in-spectra",
        ),
        pytest.param(
            "src/estel/data/_moments.py",
            "g = backend.xp.einsum('ij,jk->ik', a, b)\n",
            "uses `backend.xp.einsum`",
            id="contraction-einsum",
        ),
        pytest.param(
            "src/estel/wavelets/_operator.py",
            "y = x.tensordot(k, 1)\n",
            "Write it as `backend.matmul(a, b)`",
            id="contraction-method-on-an-array",
        ),
        pytest.param(
            "src/estel/statistics/_normalization.py",
            "y = backend.xp.linalg.matmul(a, b)\n",
            "uses `backend.xp.linalg.matmul`",
            id="contraction-array-api-linalg",
        ),
        pytest.param(
            "src/estel/data/_moments.py",
            "y = x.matmul(y)\n",
            "uses `x.matmul`",
            id="contraction-matmul-method",
        ),
        pytest.param(
            "src/estel/scattering/_loop.py",
            "product = operator.matmul\n",
            "uses `operator.matmul`",
            id="contraction-operator-module-not-called",
        ),
        pytest.param(
            "src/estel/scattering/_loop_tensor_prod.py",
            "y = current_backend().matmul(a, b)\n",
            "uses `current_backend().matmul`",
            id="contraction-on-a-call",
        ),
        pytest.param(
            "src/estel/spectra/_estimators.py",
            "y = xp.vdot(a, b)\n",
            "uses `xp.vdot`",
            id="contraction-vdot",
        ),
        pytest.param(
            "src/estel/data/_healpix.py",
            "from ..backend import matmul\n",
            "imports `matmul` from `..backend`",
            id="contraction-relative-import",
        ),
        pytest.param(
            "src/estel/spectra/_bins.py",
            "from operator import matmul\n",
            "imports `matmul` from `operator`",
            id="contraction-import",
        ),
        pytest.param(
            "src/estel/statistics/_layout.py",
            "y = a @ b\n",
            "uses `@`, a contraction",
            id="contraction-operator",
        ),
        pytest.param(
            "src/estel/scattering/_loop.py",
            "a @= b\n",
            "`np.matmul(a, b)` for NumPy arrays",
            id="contraction-augassign",
        ),
        pytest.param(
            "src/estel/scattering/_loop.py",
            "w = data._conv(x, kernels, 0)\n",
            "uses the geometry hook `_conv` outside estel.wavelets and estel.data",
            id="hook-conv-in-l2",
        ),
        pytest.param(
            "src/estel/functional/_scattering.py",
            "y = data._downsample(x, weights, level)\n",
            "uses the geometry hook `_downsample`",
            id="hook-downsample-in-l2",
        ),
        pytest.param(
            "src/estel/scattering/_plan.py",
            "crop = data._crop_weights\n",
            "uses the geometry hook `_crop_weights`",
            id="hook-crop-weights-not-called",
        ),
        pytest.param(
            "src/estel/scattering/_loop_tensor_prod.py",
            "w = data._conv_along(x, tables, level, block=0)\n",
            "uses the geometry hook `_conv_along`",
            id="hook-conv-along-in-l2",
        ),
        pytest.param(
            "src/estel/statistics/_layout.py",
            "down = data._downsample_along\n",
            "uses the geometry hook `_downsample_along`",
            id="hook-downsample-along-not-called",
        ),
        pytest.param(
            "src/estel/statistics/_statistics.py",
            "crop = getattr(data, '_crop_weights_along')(level, border, block=0)\n",
            "go through one (`WaveletOperatorSingleDomain` in `estel.wavelets._operator`",
            id="hook-crop-weights-along-getattr",
        ),
        pytest.param(
            "src/estel/spectra/_bins.py",
            "columns[0] = 1.0\n",
            "writes into an array in place (`columns[...] = ...`)",
            id="subscript-assign-in-spectra",
        ),
    ],
)
def test_crafted_violation_fails(tmp_path: Path, path: str, source: str, message: str) -> None:
    root = fake_repo(tmp_path, {path: source})
    code, _, err = check(root)
    assert code == 1
    assert message in err
    assert f"check_layers: {path}:" in err


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("s4[:, j1] = cov(u1, u2)\n", id="subscript-assign"),
        pytest.param("kernel[0] += 1\n", id="subscript-augassign"),
        pytest.param("torch.add(a, b, out=a)\n", id="out-keyword"),
        pytest.param("x.copy_(y)\n", id="inplace-method"),
        pytest.param("f(x, inplace=True)\n", id="inplace-keyword"),
    ],
)
def test_in_place_allowed_outside_l1_l2(tmp_path: Path, source: str) -> None:
    for path in ("src/estel/backend/torch/_conv.py", "src/estel/_spec/cartesian.py"):
        write(tmp_path, {path: source})
    code, _, err = check(fake_repo(tmp_path))
    assert code == 0, err


def test_contractions_allowed_through_the_primitive_numpy_and_l0(tmp_path: Path) -> None:
    """The L0 primitive and NumPy (the plan builders) may contract in L1 and L2; L0 and the
    oracle are outside the rule."""
    l2 = (
        "y = backend.matmul(a, b)\nv = self._backend.matmul(a, b)\nz = np.matmul(a, b)\n"
        "w = numpy.einsum('i,i', a, a)\nfrom numpy import tensordot\n"
    )
    outside = "y = a @ b\nz = jnp.matmul(a, b, precision=p)\n"
    files = {
        "src/estel/spectra/_estimators.py": l2,
        "src/estel/backend/jax/_ops.py": outside,
        "src/estel/_spec/healpix.py": outside,
    }
    code, _, err = check(fake_repo(tmp_path, files))
    assert code == 0, err


def test_every_violation_is_reported(tmp_path: Path) -> None:
    source = "x[0] = 1\nx.add_(y)\nf(out=x)\n"
    code, _, err = check(fake_repo(tmp_path, {"src/estel/data/_base.py": source}), script=True)
    assert code == 1
    for line in (1, 2, 3):
        assert f"src/estel/data/_base.py:{line}:" in err
    assert "3 violation(s)" in err


def test_missing_package_fails(tmp_path: Path) -> None:
    code, _, err = check(tmp_path)
    assert code == 1
    assert "Pass the repository root with --root" in err
