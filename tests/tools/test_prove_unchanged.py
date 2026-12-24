"""tools/prove_unchanged.py sees a difference (task T7.2, #193): the positive control.

On crafted outputs and dumps, without running the cases: a one-bit change in an output, a
changed ``_key``, a changed function body are each detected, and a rename recorded in the table
is not a difference. The full run (minutes) is not a test of the suite.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from prove_unchanged import (
    BEYOND,
    EQUAL,
    ERROR,
    EXPECTED_FAILURES,
    WITHIN,
    Job,
    Names,
    Row,
    canonical_dump,
    compare_bodies,
    compare_outputs,
    compare_runs,
    compare_trees,
    function_bodies,
    imported_from,
    report,
)

from .conftest import write

NO_NAMES = Names([])


def _done(old: str, new: str) -> Row:
    return Row(old=old, new=new, kind="rename", task="T7.7", done=True)


def _class(module: str, name: str) -> type:
    return type(name, (), {"__module__": module, "__qualname__": name})


@dataclasses.dataclass(frozen=True)
class _Plan:
    geometry: Any
    J: int
    scale: float
    table: Any


def _plan(**change: Any) -> _Plan:
    values = {
        "geometry": _class("estel.scattering._plan", "PlanarPlan"),
        "J": 2,
        "scale": 0.5,
        "table": np.arange(6.0),
    }
    return _Plan(**{**values, **change})


def _outputs(values: Any) -> dict[str, Any]:
    return {"2d/S1": values, "2d/plan._key": ("dump", canonical_dump(_plan(), NO_NAMES))}


def test_equal_outputs_are_equal() -> None:
    values = np.random.default_rng(0).standard_normal(8)
    assert (
        compare_outputs("2d/torch/float64", _outputs(values), _outputs(values.copy()), "float64")
        == []
    )


def test_one_bit_is_seen_and_found_within_the_tolerance() -> None:
    values = np.random.default_rng(0).standard_normal(8)
    changed = values.copy()
    changed.view(np.int64)[3] ^= 1  # the last bit of one value
    [difference] = compare_outputs("c", _outputs(values), _outputs(changed), "float64")
    assert difference.status == WITHIN
    assert difference.where == "c/2d/S1"
    assert "largest absolute difference" in difference.detail


@pytest.mark.parametrize(
    ("change", "status"),
    [
        pytest.param(lambda v: v * (1 + 1e-6), BEYOND, id="beyond-rtol-float64"),
        pytest.param(lambda v: np.where(np.arange(v.size) == 2, np.nan, v), BEYOND, id="nan"),
        pytest.param(lambda v: v.astype(np.float32), BEYOND, id="dtype"),
        pytest.param(lambda v: v[:-1], BEYOND, id="shape"),
    ],
)
def test_a_larger_difference_is_beyond(change: Any, status: int) -> None:
    values = np.random.default_rng(0).standard_normal(8)
    [difference] = compare_outputs("c", _outputs(values), _outputs(change(values)), "float64")
    assert difference.status == status


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"J": 3}, id="an-integer"),
        pytest.param({"scale": np.nextafter(0.5, 1.0)}, id="one-bit-of-a-float"),
        pytest.param({"table": np.arange(6.0)[::-1].copy()}, id="an-array"),
        pytest.param(
            {"geometry": _class("estel.scattering._plan", "TensorProdPlan")}, id="a-class"
        ),
    ],
)
def test_a_changed_key_is_seen(change: dict[str, Any]) -> None:
    base = {"k": ("dump", canonical_dump(_plan(), NO_NAMES))}
    branch = {"k": ("dump", canonical_dump(_plan(**change), NO_NAMES))}
    [difference] = compare_outputs("c", base, branch, "float64")
    assert difference.status == BEYOND
    assert "the dumps differ" in difference.detail


def test_a_class_renamed_through_the_table_is_the_same() -> None:
    names = Names([_done("estel.scattering._plan:PlanarPlan", "STPlanSingleDomain")])
    renamed = _plan(geometry=_class("estel.scattering._plan", "STPlanSingleDomain"))
    assert canonical_dump(renamed, names) == canonical_dump(_plan(), NO_NAMES)
    assert canonical_dump(renamed, NO_NAMES) != canonical_dump(_plan(), NO_NAMES)


def test_the_class_of_a_split_row_is_the_same_and_another_class_differs() -> None:
    old = "estel.wavelets._operator:WaveletPlan"
    names = Names(
        [
            Row(old, "WaveletPlanSingleDomain", "rename", "T7.5", True),
            Row(old, "WaveletPlanCartesian", "split", "T7.5", True),
        ]
    )
    main = _plan(geometry=_class("estel.wavelets._operator", "WaveletPlan"))
    for new in ("WaveletPlanSingleDomain", "WaveletPlanCartesian"):
        branch = _plan(geometry=_class("estel.wavelets._operator", new))
        assert canonical_dump(branch, names) == canonical_dump(main, NO_NAMES)
    other = _plan(geometry=_class("estel.wavelets._operator", "WaveletPlanHealpix"))
    assert canonical_dump(other, names) != canonical_dump(main, NO_NAMES)
    # The methods of the split class keep their names: compared as bodies of their own.
    method = names.canonical("estel.wavelets._operator", "WaveletPlanCartesian.bank")
    assert method == "estel.wavelets._operator:WaveletPlanCartesian.bank"
    assert names.resolve(old).__name__ == "WaveletPlanSingleDomain"


def test_a_module_renamed_through_the_table_is_the_same() -> None:
    names = Names([_done("estel.data._planar", "estel.data._cartesian")])
    assert names.canonical("estel.data._cartesian", "Data2D") == "estel.data._planar:Data2D"
    split = Names(
        [
            Row(
                "estel._spec.planar",
                "estel._spec.common, estel._spec.cartesian",
                "split",
                "T7.3",
                True,
            )
        ]
    )
    assert split.canonical("estel._spec.common", "spec_apply") == "estel._spec.planar:spec_apply"
    assert split.new_modules("estel._spec.planar") == [
        "estel._spec.common",
        "estel._spec.cartesian",
    ]


def test_an_output_or_a_run_on_one_side_only_is_beyond() -> None:
    values = np.zeros(2)
    [difference] = compare_outputs("c", {"a": values, "b": values}, {"a": values}, "float64")
    assert difference.status == BEYOND
    job = Job("2d-periodic", "torch", "float64")
    base = {job: {"outputs": {"a": values}}}
    [crash] = compare_runs(base, {job: {"crash": "Traceback\nImportError: no module"}})
    assert crash.status == BEYOND


SOURCE = '''
class PlanarPlan:
    def size(self):
        """The size."""
        return self.J * 2


def build(plan):
    return PlanarPlan()
'''


def _bodies(root: Path, source: str, rows: list[Row]) -> dict[str, str]:
    write(root, {"src/estel/scattering/_plan.py": source})
    return function_bodies(root / "src", Names(rows))


def test_a_changed_body_is_listed_and_a_renamed_one_is_not(tmp_path: Path) -> None:
    base = _bodies(tmp_path / "main", SOURCE, [])
    renamed = SOURCE.replace("PlanarPlan", "STPlanSingleDomain").replace("The size.", "Its size.")
    rows = [_done("estel.scattering._plan:PlanarPlan", "STPlanSingleDomain")]
    assert compare_bodies(base, _bodies(tmp_path / "renamed", renamed, rows)) == {
        "differ": [],
        "main only": [],
        "branch only": [],
    }
    changed = SOURCE.replace("self.J * 2", "2 * self.J")
    listed = compare_bodies(base, _bodies(tmp_path / "changed", changed, []))
    assert listed["differ"] == ["estel.scattering._plan:PlanarPlan.size"]
    unrecorded = compare_bodies(base, _bodies(tmp_path / "unrecorded", renamed, []))
    assert "estel.scattering._plan:PlanarPlan.size" in unrecorded["main only"]


def test_the_verdict_is_the_worst_difference(capsys: pytest.CaptureFixture[str]) -> None:
    no_bodies: dict[str, list[str]] = {"differ": [], "main only": [], "branch only": []}
    assert report({}, [], no_bodies, 1.0) == EQUAL
    values = np.random.default_rng(0).standard_normal(4)
    near = values.copy()
    near.view(np.int64)[0] ^= 1
    within = compare_outputs("c", {"x": values}, {"x": near}, "float64")
    assert report({}, within, no_bodies, 1.0) == WITHIN
    beyond = compare_outputs("c", {"x": values}, {"x": values + 1}, "float64")
    assert report({}, within + beyond, no_bodies, 1.0) == BEYOND
    assert "Verdict 2" in capsys.readouterr().out


def _raised(kind: str) -> dict[str, Any]:
    return {"outputs": {"error": ("dump", ("raises", kind))}}


def test_a_case_that_raises_on_both_trees_proves_nothing_unless_expected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(EXPECTED_FAILURES, ("cross", "jax"), "a reason")
    expected = Job("cross", "jax", "float64")
    unexpected = Job("2d-periodic", "jax", "float64")
    runs = {expected: _raised("NotImplementedError"), unexpected: _raised("ValueError")}
    differences = {d.where: d for d in compare_runs(runs, runs)}
    assert differences[expected.label].status == EQUAL
    assert "as expected" in differences[expected.label].detail
    assert differences[unexpected.label].status == ERROR


@pytest.mark.parametrize(
    ("a", "b"),
    [
        pytest.param(slice(0, 3), slice(1, 4), id="slice"),
        pytest.param(np.dtype("<f8"), np.dtype(">f8"), id="dtype-byte-order"),
        pytest.param(range(3), range(4), id="range"),
    ],
)
def test_value_types_are_dumped_by_their_value(a: Any, b: Any) -> None:
    assert canonical_dump(a, NO_NAMES) == canonical_dump(a, NO_NAMES)
    assert canonical_dump(a, NO_NAMES) != canonical_dump(b, NO_NAMES)


def test_an_opaque_object_is_refused() -> None:
    with pytest.raises(TypeError, match="no canonical form"):
        canonical_dump(object(), NO_NAMES)


def test_the_tree_of_the_imported_estel_is_checked(tmp_path: Path) -> None:
    tree = tmp_path / "estel"
    assert imported_from(str(tree / "src/estel/__init__.py"), tree)
    assert not imported_from(str(tmp_path / "estel-other/src/estel/__init__.py"), tree)
    assert not imported_from(str(tmp_path / ".venv/estel/__init__.py"), tree)


MOVED = """
class DataHealpix:
    def _conv(self, x):
        return x


def scatter(data, x):
    return data._conv(x)
"""


def test_a_new_name_that_main_already_has_is_not_mapped_back(tmp_path: Path) -> None:
    base_source = MOVED + "\n\ndef _planar_conv(data, x):\n    return x + 1\n"
    branch_source = (
        MOVED + "\n\nclass DataCartesian:\n    def _conv(self, x):\n        return x + 1\n"
    )
    move = Row(
        "estel.data._planar:_planar_conv",
        "estel.data._planar:DataCartesian._conv",
        "move",
        "T7.4",
        True,
    )
    write(tmp_path / "main", {"src/estel/data/_planar.py": base_source})
    write(
        tmp_path / "branch",
        {
            "src/estel/data/_planar.py": branch_source,
            "tools/renamed_names.toml": f"row = [\n    {{ old = {move.old!r}, new = {move.new!r}, "
            f'kind = "{move.kind}", task = "{move.task}", done = true }},\n]\n',
        },
    )
    listed = compare_trees(tmp_path / "main", tmp_path / "branch")
    assert "estel.data._planar:scatter" not in listed["differ"]
    assert "estel.data._planar:DataHealpix._conv" not in listed["differ"]


def test_a_tree_compared_with_itself_lists_no_body(tmp_path: Path) -> None:
    """A done row whose new bare name ``main`` also defines (T7.4: ``_planar_conv`` became
    ``DataCartesian._conv``, beside ``Data._conv``): both trees read ``_conv`` the same way, so
    ``main`` against itself lists nothing."""
    source = (
        "class Data:\n    def _conv(self, x):\n        return x\n\n\n"
        "class DataCartesian(Data):\n    def _conv(self, x):\n        return x + 1\n\n\n"
        "def scatter(data, x):\n    return data._conv(x)\n"
    )
    move = (
        '{ old = "estel.data._planar:_planar_conv", new = "estel.data._planar:DataCartesian._conv"'
    )
    table = f'row = [\n    {move}, kind = "move", task = "T7.4", done = true }},\n]\n'
    write(tmp_path, {"src/estel/data/_planar.py": source, "tools/renamed_names.toml": table})
    assert compare_trees(tmp_path, tmp_path) == {"differ": [], "main only": [], "branch only": []}
