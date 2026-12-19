"""The demonstration of the README: a 2D synthesis of the turbulence map, as a GIF.

Run it with ``make demo``. It writes two files beside it:

- ``synthesis.gif``: the initial noise, the final synthesis and the target, with the running map
  sliding in front of them, from the noise onto the final synthesis;
- ``iteration_20.npz``: the map at iteration 20 and the first 20 losses, which the check
  ``tests/synthesis/test_demo.py`` compares with a run of 20 iterations.

The synthesis is the path of a user: ``estel.synthesize_from_maps`` on the target, with its
defaults (100 iterations, seed 0), on CPU, in float32, with one argument more, an explicit start
``init``. The public API does not give back its default start, and the GIF shows the start. The
start is a Gaussian white noise of fixed seed, which the synthesis pre-filters (maths.md
M-SYN-INIT, M-SYN-NYQ); the panel ``INITIAL NOISE`` shows it after that filter, written here in
NumPy.

The script uses the public API of ESTEL, NumPy, matplotlib (the colour map, and a font where
Helvetica Neue is not installed) and Pillow (the GIF). The check imports it, and uses only
:func:`target_map`, :func:`start` and :func:`synthesize`: matplotlib and Pillow are imported by
:func:`make_gif` alone, so that the check runs without them.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np

import estel

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GIF = HERE / "synthesis.gif"
CHECK = HERE / "iteration_20.npz"

# The target: turbulence map 0, 64 x 64, of the reference inputs (reference, Appendix B.5).
TARGET_FILE = REPO / "tests" / "reference" / "statistics_default_2d.npz"
TARGET_KEY = "turbulence.input.field"

START_SEED = 0
"""The seed of NumPy's generator that draws the explicit start."""
MAX_ITER = 100
"""The iterations of the demonstration: the default of ``synthesize_from_maps``."""
CHECK_ITER = 20
"""The iterations of the check. A run of 20 iterations is, bit for bit, the first 20 iterations
of the demonstration; fewer could stop earlier, on the cap of evaluations (M-SYN-LBFGS)."""

# The frames: iterations 1 to 19 one by one, 20 to 48 two by two, 52 to 100 four by four.
FRAMES = (*range(1, 20), *range(20, 49, 2), *range(52, 101, 4))
FRAME_MS = 35.87
"""The mean duration of a moving frame. A GIF stores durations in hundredths of a second, so the
cumulative times are rounded: the frames last 30 or 40 ms."""
HOLD_MS = 2000
"""The last frame is held 2 s before the loop starts again."""

# The layout, in pixels of the GIF.
SCALE = 4  # a pixel of the map is drawn as SCALE x SCALE pixels: 256 for 64
MARGIN = 8
SPACE = 64  # between two panels
CONTOUR = 4  # the contour around each map
TITLE_SIZE = 22
TITLE_GAP = 12  # from a title's baseline to the map above it, or from a map to the title under it
TITLE_ROW = 38  # the row of the titles, above the maps and under them
GRAY = (0x4A, 0x51, 0x68)  # the gray of the logo's tagline
COLOUR_MAP = "magma"
HELVETICA = Path("/System/Library/Fonts/HelveticaNeue.ttc")


def target_map() -> np.ndarray:
    """The target: turbulence map 0, a ``(64, 64)`` float64 array."""
    with np.load(TARGET_FILE) as stored:
        return np.asarray(stored[TARGET_KEY][0, 0], dtype=np.float64)


# The README shows the call of start() and synthesize() as a user writes it: change them together.
def start(shape: tuple[int, int]) -> np.ndarray:
    """The explicit start: a Gaussian white noise of unit variance, in float32, the dtype of the
    run, so that the synthesis starts from exactly these numbers."""
    return np.random.default_rng(START_SEED).standard_normal(shape).astype(np.float32)


def synthesize(max_iter: int, checkpoint_dir: Path | None = None) -> Any:
    """The demonstration's call, ``max_iter`` iterations: on the default device and in the
    default dtype, which the caller sets (CPU, float32). With ``checkpoint_dir``, the running
    map of every iteration is written there; checkpoints do not change the run."""
    target = target_map()
    checkpoints: dict[str, Any] = (
        {} if checkpoint_dir is None else {"checkpoint_every": 1, "checkpoint_dir": checkpoint_dir}
    )
    return estel.synthesize_from_maps(
        target, init=start(target.shape), max_iter=max_iter, **checkpoints
    )


def to_numpy(field: Any) -> np.ndarray:
    """An array of the backend as a NumPy array."""
    return np.asarray(field.detach().cpu().numpy() if hasattr(field, "detach") else field)


def nyquist(x: np.ndarray) -> np.ndarray:
    """The Nyquist pre-filter of the synthesis (maths.md M-SYN-NYQ), in NumPy: the modes outside
    the disc of radius min(N1, N2) / 2 are set to 0."""
    n1, n2 = x.shape
    k1, k2 = np.fft.fftfreq(n1) * n1, np.fft.fftfreq(n2) * n2
    keep = k1[:, None] ** 2 + k2[None, :] ** 2 <= (min(n1, n2) / 2) ** 2
    return np.real(np.fft.ifft2(np.fft.fft2(x) * keep))


def running_maps(
    checkpoint_dir: Path, final: np.ndarray
) -> tuple[dict[int, np.ndarray], float, float]:
    """The running maps of the frames, in the target's units, and the standard deviation sigma
    and the mean mu of the de-standardisation.

    A checkpoint holds the running field u in the target's standardised units (M-SYN-INIT); the
    result is it de-standardised, x = u sigma + mu (M-SYN-OUT). A least-squares fit between the
    last checkpoint and the result reads sigma and mu back, with the public API only.
    """
    running = {}
    for k in FRAMES:
        with np.load(checkpoint_dir / f"checkpoint_{k:06d}.npz") as stored:
            running[k] = np.asarray(stored["field"], dtype=np.float64).reshape(final.shape)
    last = running[MAX_ITER].ravel()
    design = np.stack([last, np.ones_like(last)], axis=1)
    (sigma, mu), *_ = np.linalg.lstsq(design, final.ravel(), rcond=None)
    return {k: u * sigma + mu for k, u in running.items()}, float(sigma), float(mu)


def title_font(size: int) -> Any:
    """Helvetica Neue Bold where it is installed (macOS), else matplotlib's DejaVu Sans Bold,
    with a warning. No font is kept in the repository."""
    import matplotlib
    from PIL import ImageFont

    if HELVETICA.exists():
        for index in range(16):
            try:
                font = ImageFont.truetype(str(HELVETICA), size, index=index)
            except OSError:
                break
            if font.getname() == ("Helvetica Neue", "Bold"):
                return font
    dejavu = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
    warnings.warn(
        f"Helvetica Neue Bold is not installed ({HELVETICA}): the titles of the GIF are in "
        f"matplotlib's DejaVu Sans Bold. Make the GIF of the README on macOS to keep its font.",
        stacklevel=2,
    )
    return ImageFont.truetype(str(dejavu), size)


def make_gif(
    initial: np.ndarray,
    running: dict[int, np.ndarray],
    final: np.ndarray,
    target: np.ndarray,
    path: Path,
) -> int:
    """Write the GIF and return its size in bytes.

    Three panels, 64 pixels apart: ``INITIAL NOISE``, ``FINAL SYNTHESIS``, ``TARGET``, each map
    in a gray contour. The running map is drawn in front, in the same contour, ``ITERATION k``
    under it; it slides by frame from the place of the initial noise onto the place of the final
    synthesis. One colour scale for every map: the target's 0.5 and 99.5 percentiles.
    """
    from matplotlib import colormaps
    from PIL import Image, ImageDraw

    colour_map = colormaps[COLOUR_MAP]
    lo, hi = np.percentile(target, [0.5, 99.5])
    side = target.shape[0] * SCALE
    font = title_font(TITLE_SIZE)

    def tile(x: np.ndarray) -> Image.Image:
        rgb = (colour_map(np.clip((x - lo) / (hi - lo), 0.0, 1.0))[..., :3] * 255).astype(np.uint8)
        return Image.fromarray(np.repeat(np.repeat(rgb, SCALE, axis=0), SCALE, axis=1))

    def contour(draw: ImageDraw.ImageDraw, x0: int) -> None:
        draw.rectangle(
            [
                (x0 - CONTOUR, y_map - CONTOUR),
                (x0 + side + CONTOUR - 1, y_map + side + CONTOUR - 1),
            ],
            outline=GRAY,
            width=CONTOUR,
        )

    x_initial = MARGIN
    x_final = x_initial + side + SPACE
    x_target = x_final + side + SPACE
    y_map = TITLE_ROW
    width = x_target + side + MARGIN
    height = y_map + side + TITLE_ROW + MARGIN

    base = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(base)
    for x0, title, x in (
        (x_initial, "INITIAL NOISE", initial),
        (x_final, "FINAL SYNTHESIS", final),
        (x_target, "TARGET", target),
    ):
        base.paste(tile(x), (x0, y_map))
        contour(draw, x0)
        draw.text((x0 + side // 2, y_map - TITLE_GAP), title, fill=GRAY, font=font, anchor="ms")

    frames = []
    for i, k in enumerate(FRAMES):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        x0 = round(x_initial + (x_final - x_initial) * i / (len(FRAMES) - 1))
        frame.paste(tile(running[k]), (x0, y_map))
        contour(draw, x0)
        draw.text(
            (x0 + side // 2, y_map + side + TITLE_GAP),
            f"ITERATION {k}",
            fill=GRAY,
            font=font,
            anchor="mt",
        )
        frames.append(frame)

    palette = frames[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    ends = [round(FRAME_MS * (j + 1) / 10) * 10 for j in range(len(FRAMES) - 1)]
    durations = [b - a for a, b in zip([0, *ends[:-1]], ends, strict=True)] + [HOLD_MS]
    indexed[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return path.stat().st_size


def main() -> None:
    estel.set_default_device("cpu")
    estel.set_default_dtype("float32")
    target = target_map()
    with tempfile.TemporaryDirectory() as tmp:
        demo_dir, check_dir = Path(tmp) / "demo", Path(tmp) / "check"
        result = synthesize(MAX_ITER, demo_dir)
        if result.n_iter != MAX_ITER:
            sys.exit(
                f"The demonstration stopped after {result.n_iter} iterations, not {MAX_ITER}: "
                "its GIF needs every iteration up to 100. Look at what changed in the stopping "
                "rules of the synthesis (maths.md M-SYN-LBFGS)."
            )
        final = to_numpy(result.field).astype(np.float64)
        running, sigma, mu = running_maps(demo_dir, final)
        # The check's run is the demonstration's first 20 iterations, bit for bit.
        check = synthesize(CHECK_ITER, check_dir)
        same_losses = np.array_equal(check.losses, result.losses[:CHECK_ITER])
        with (
            np.load(demo_dir / f"checkpoint_{CHECK_ITER:06d}.npz") as a,
            np.load(check_dir / f"checkpoint_{CHECK_ITER:06d}.npz") as b,
        ):
            same_field = np.array_equal(a["field"], b["field"])
        if not (same_losses and same_field):
            sys.exit(
                f"A run of {CHECK_ITER} iterations is not the first {CHECK_ITER} iterations of "
                f"the demonstration (losses equal: {same_losses}, map equal: {same_field}), so "
                "tests/synthesis/test_demo.py would check another run: nothing written."
            )
    np.savez_compressed(CHECK, field=to_numpy(check.field), losses=check.losses)
    initial = nyquist(start(target.shape).astype(np.float64)) * sigma + mu
    size = make_gif(initial, running, final, target, GIF)
    for path, n_bytes in ((GIF, size), (CHECK, CHECK.stat().st_size)):
        print(f"{path.relative_to(REPO)}: {n_bytes:,} bytes")


if __name__ == "__main__":
    main()
