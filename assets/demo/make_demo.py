"""The demonstration of the README: 2D syntheses of the turbulence map and of smooth blobs, as
two GIFs.

Run it with ``make demo``. It writes three files beside it:

- ``synthesis-light.gif`` and ``synthesis-dark.gif``: a row for each target, the turbulence map
  above and the blobs under it, with the initial noise, the final synthesis and the target; the
  two running maps slide together in front of them, from the noise onto the final synthesis; one
  GIF for a light page, one for a dark page (``THEMES``), each with a transparent background;
- ``check.npz``: the map at iteration 11 and the 11 losses of the same call in float64, on the
  turbulence map alone, and the defaults of ``synthesize_from_maps`` that the demonstration
  relies on, which the check ``tests/synthesis/test_demo.py`` compares with.

Each synthesis is the path of a user: ``estel.synthesize_from_maps`` on the target, with its
defaults (100 iterations, seed 0), on CPU, in float32, with one argument more, an explicit start
``init``. The public API does not give back its default start, and the GIF shows the start. The
start is a Gaussian white noise of fixed seed, which the synthesis pre-filters (maths.md
M-SYN-INIT, M-SYN-NYQ); the panel ``INITIAL NOISE`` shows it after that filter, written here in
NumPy.

The check runs the same call in float64, for 11 iterations, not the GIF's float32 run: in
float32, L-BFGS takes another path from its first step on another machine (CI's x86 runner
against an Apple M1 Pro), so a float32 run cannot be compared across machines. The check does not
see a change that acts on the blobs alone, such as one of the bound of the index (M-SYN-INIT):
run ``make demo`` by hand after such a change.

The script uses the public API of ESTEL, NumPy, matplotlib (the colour map, and a font where
Helvetica Neue is not installed) and Pillow (the GIF). The check imports it, and uses only
:func:`target_map`, :func:`start`, :func:`synthesize` and :func:`defaults`: matplotlib and Pillow
are imported by :func:`make_gif` alone, so that the check runs without them.
"""

from __future__ import annotations

import inspect
import json
import struct
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

import estel

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHECK = HERE / "check.npz"

# The first target: turbulence map 0, 64 x 64, of the reference inputs (reference, Appendix B.5).
TARGET_FILE = REPO / "tests" / "reference" / "statistics_default_2d.npz"
TARGET_KEY = "turbulence.input.field"

# The second target: smooth Gaussian bumps on a periodic 64 x 64 map, and a weak white noise.
BLOBS_SEED = 1767
"""The seed of NumPy's generator that draws the centres of the blobs, then their noise, chosen
among the first 3000: its centres are 16 pixels or more from one another and 8 or more from the
edges of the map."""
N_BLOBS = 6
BLOBS_WIDTH = 3.0
"""The standard deviation of each bump, in pixels."""
BLOBS_NOISE = 1e-3
"""The standard deviation of the noise, the height of a bump being 1."""

START_SEED = 0
"""The seed of NumPy's generator that draws the explicit start, the same for both targets."""
MAX_ITER = 100
"""The iterations of the demonstration: the default of ``synthesize_from_maps``."""
CHECK_ITER = 11
"""The iterations of the check's run."""
CHECK_MAX_ITER = 12
"""The ``max_iter`` of the check's run. L-BFGS also stops at ⌊5 x ``max_iter`` / 4⌋ evaluations
of the loss (M-SYN-LBFGS): in float64, ``max_iter=11`` stops after 9 iterations, and
``max_iter=12`` (15 evaluations) after 11, bit for bit the first 11 iterations of a longer run.
Until LF59 and LF70, ``max_iter=12`` stopped after 10; none stops after 10 now."""
CHECK_DTYPE = "float64"
"""The dtype of the check's run: in float64, rounding moves the map by about 1e-15 and a change of
the statistics by 1e-3 or more (measured at iteration 10, on PR #403)."""
NOT_SETTINGS = ("init", "checkpoint_every", "checkpoint_dir", "resume_from")
"""The keywords of ``synthesize_from_maps`` that are not defaults the demonstration relies on:
``init``, which the README's lines pass, and those that do not change the run. ``max_iter``
stays: the script passes 100, but the README's lines rely on its default."""

# The frames: iterations 1 to 19 one by one, 20 to 48 two by two, 52 to 100 four by four.
FRAMES = (*range(1, 20), *range(20, 49, 2), *range(52, 101, 4))
FRAME_MS = 35.87
"""The mean duration of a moving frame. A GIF stores durations in hundredths of a second, so the
cumulative times are rounded: the frames last 30 or 40 ms."""
HOLD_MS = 2000
"""The last frame is held 2 s before the loop starts again."""
FIRST_MS = 40
"""The first frame, the static panels without the running map, at the start of each loop."""

# The layout, in pixels of the GIF.
SCALE = 4  # a pixel of the map is drawn as SCALE x SCALE pixels: 256 for 64
MARGIN = 8
SPACE = 64  # between two panels
ROW_SPACE = 28  # between the maps of the two rows
CONTOUR = 4  # the contour around each map
TITLE_SIZE = 22
TITLE_GAP = 12  # from a title's baseline to the map above it, or from a map to the title under it
TITLE_ROW = 38  # the row of the titles, above the upper maps and under the lower ones
THEMES = {
    "light": {"background": (0xFF, 0xFF, 0xFF), "gray": (0x4A, 0x51, 0x68)},
    "dark": {"background": (0x0D, 0x11, 0x17), "gray": (0xA9, 0xAF, 0xC6)},
}
"""For each GIF, ``synthesis-<theme>.gif``: the background of the page it is made for, white or
GitHub's dark background, and the gray of its titles and contours, that of the tagline of the
logo of the same theme (``assets/logo/estel-logo-light.svg``, ``estel-logo-dark-transparent.svg``).
The GIF is drawn on that background, which then becomes transparent: the anti-aliased edges of
the titles and contours stay blended with it, so that the GIF shows no halo on its page."""
COLOUR_MAP = "magma"
HELVETICA = Path("/System/Library/Fonts/HelveticaNeue.ttc")


def target_map() -> np.ndarray:
    """The first target: turbulence map 0, a ``(64, 64)`` float64 array."""
    with np.load(TARGET_FILE) as stored:
        return np.asarray(stored[TARGET_KEY][0, 0], dtype=np.float64)


def blobs_map() -> np.ndarray:
    """The second target: ``N_BLOBS`` Gaussian bumps of height 1 at random places of a periodic
    map, and a weak white noise, a ``(64, 64)`` float64 array."""
    rng = np.random.default_rng(BLOBS_SEED)
    n = 64
    y, x = np.indices((n, n))
    out = np.zeros((n, n))
    for cy, cx in rng.uniform(0, n, (N_BLOBS, 2)):
        dy, dx = (y - cy + n / 2) % n - n / 2, (x - cx + n / 2) % n - n / 2
        out += np.exp(-(dy**2 + dx**2) / (2 * BLOBS_WIDTH**2))
    return out + BLOBS_NOISE * rng.standard_normal((n, n))


# The README shows the call of start() and synthesize() as a user writes it: change them together.
def start(shape: tuple[int, int]) -> np.ndarray:
    """The explicit start: a Gaussian white noise of unit variance, in float32, the dtype of the
    GIF's run, so that the synthesis starts from exactly these numbers (in float64 too)."""
    return np.random.default_rng(START_SEED).standard_normal(shape).astype(np.float32)


def synthesize(
    max_iter: int, checkpoint_dir: Path | None = None, target: np.ndarray | None = None
) -> Any:
    """The demonstration's call, ``max_iter`` iterations on ``target`` (by default the turbulence
    map, which the check runs), on the default device and in the default dtype, which the caller
    sets (CPU; float32 for the GIF, float64 for the check). With ``checkpoint_dir``, the running
    map of every iteration is written there; checkpoints do not change the run."""
    target = target_map() if target is None else target
    checkpoints: dict[str, Any] = (
        {} if checkpoint_dir is None else {"checkpoint_every": 1, "checkpoint_dir": checkpoint_dir}
    )
    return estel.synthesize_from_maps(
        target, init=start(target.shape), max_iter=max_iter, **checkpoints
    )


def defaults() -> dict[str, Any]:
    """The defaults of ``synthesize_from_maps`` that the demonstration relies on, read from its
    current signature: ``max_iter``, ``history_size``, ``lr``, ``seed`` and the others.

    The check compares them with those stored by ``make demo``: a change of a default such as
    ``history_size`` (50) acts only after more iterations than the check runs.
    """
    return {
        name: parameter.default
        for name, parameter in inspect.signature(estel.synthesize_from_maps).parameters.items()
        if parameter.default is not inspect.Parameter.empty and name not in NOT_SETTINGS
    }


def to_numpy(field: Any) -> np.ndarray:
    """An array of the backend as a NumPy array."""
    return np.asarray(field.detach().cpu().numpy() if hasattr(field, "detach") else field)


def nyquist(x: np.ndarray) -> np.ndarray:
    """The Nyquist pre-filter of the synthesis (maths.md M-SYN-NYQ), in NumPy: the modes beyond
    1/2 cycle per pixel are set to 0, those on the circle kept."""
    n1, n2 = x.shape
    k1, k2 = np.rint(np.fft.fftfreq(n1) * n1), np.rint(np.fft.fftfreq(n2) * n2)
    keep = 4 * ((k1[:, None] * n2) ** 2 + (k2[None, :] * n1) ** 2) <= (n1 * n2) ** 2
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


class Row(NamedTuple):
    """The maps of one target, in its units: a row of the GIF."""

    initial: np.ndarray
    running: dict[int, np.ndarray]
    final: np.ndarray
    target: np.ndarray


def make_row(name: str, target: np.ndarray) -> Row:
    """Run the synthesis of ``target``, called ``name`` in the error, and return its row."""
    with tempfile.TemporaryDirectory() as tmp:
        result = synthesize(MAX_ITER, Path(tmp), target)
        if result.n_iter != MAX_ITER:
            sys.exit(
                f"The synthesis of the {name} stopped after {result.n_iter} iterations, not "
                f"{MAX_ITER}: the GIF needs every iteration up to 100. Look at what changed in the stopping "
                "rules of the synthesis (maths.md M-SYN-LBFGS)."
            )
        final = to_numpy(result.field).astype(np.float64)
        running, sigma, mu = running_maps(Path(tmp), final)
    initial = nyquist(start(target.shape).astype(np.float64)) * sigma + mu
    return Row(initial, running, final, target)


def make_gif(rows: list[Row], theme: str) -> Path:
    """Write ``synthesis-<theme>.gif`` and return its path.

    Three columns, 64 pixels apart, titled once, above the upper row: ``INITIAL NOISE``, ``FINAL
    SYNTHESIS``, ``TARGET``, each map in a gray contour. The running map of each row is drawn in
    front, in the same contour, and the rows slide together, by frame, from the place of the
    initial noise onto the place of the final synthesis, one ``ITERATION k`` under the lower one.
    One colour scale for every map, in standard deviations about the mean of the target of its
    row: the 0.5 and 99.5 percentiles of the upper target, the turbulence map. The noise, the same
    in both rows, then looks the same, and the tops of the blobs are clipped. The theme gives the
    gray and the background, which is transparent in the GIF (``THEMES``).
    """
    from matplotlib import colormaps
    from PIL import Image, ImageDraw

    background, gray = THEMES[theme]["background"], THEMES[theme]["gray"]
    colour_map = colormaps[COLOUR_MAP]
    side = rows[0].target.shape[0] * SCALE
    font = title_font(TITLE_SIZE)

    upper = rows[0].target
    z_lo, z_hi = (np.percentile(upper, [0.5, 99.5]) - upper.mean()) / upper.std()

    def tile(x: np.ndarray, row: Row) -> Image.Image:
        mean, std = row.target.mean(), row.target.std()
        lo, hi = mean + z_lo * std, mean + z_hi * std
        rgb = (colour_map(np.clip((x - lo) / (hi - lo), 0.0, 1.0))[..., :3] * 255).astype(np.uint8)
        return Image.fromarray(np.repeat(np.repeat(rgb, SCALE, axis=0), SCALE, axis=1))

    def contour(draw: ImageDraw.ImageDraw, x0: int, y0: int) -> None:
        draw.rectangle(
            [(x0 - CONTOUR, y0 - CONTOUR), (x0 + side + CONTOUR - 1, y0 + side + CONTOUR - 1)],
            outline=gray,
            width=CONTOUR,
        )

    x_initial = MARGIN
    x_final = x_initial + side + SPACE
    x_target = x_final + side + SPACE
    y_maps = [TITLE_ROW + i * (side + ROW_SPACE) for i in range(len(rows))]
    width = x_target + side + MARGIN
    height = y_maps[-1] + side + TITLE_ROW + MARGIN

    base = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(base)
    columns = ((x_initial, "INITIAL NOISE"), (x_final, "FINAL SYNTHESIS"), (x_target, "TARGET"))
    for x0, title in columns:
        at = (x0 + side // 2, y_maps[0] - TITLE_GAP)
        draw.text(at, title, fill=gray, font=font, anchor="ms")
    for row, y0 in zip(rows, y_maps, strict=True):
        for (x0, _), x in zip(columns, (row.initial, row.final, row.target), strict=True):
            base.paste(tile(x, row), (x0, y0))
            contour(draw, x0, y0)

    frames = [base]  # the static panels alone, under every frame (disposal below)
    for i, k in enumerate(FRAMES):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        x0 = round(x_initial + (x_final - x_initial) * i / (len(FRAMES) - 1))
        for row, y0 in zip(rows, y_maps, strict=True):
            frame.paste(tile(row.running[k], row), (x0, y0))
            contour(draw, x0, y0)
        draw.text(
            (x0 + side // 2, y_maps[-1] + side + TITLE_GAP),
            f"ITERATION {k}",
            fill=gray,
            font=font,
            anchor="mt",
        )
        frames.append(frame)

    # 255 colours from the last frame; the 256th, the background, is the transparent one.
    palette = frames[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    colours = (palette.getpalette() or [])[: 3 * 255]
    colours += [0] * (3 * 255 - len(colours)) + list(background)
    indexed = []
    for frame in frames:
        index = np.array(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        index[np.all(np.asarray(frame) == background, axis=-1)] = 255
        image = Image.fromarray(index.astype(np.uint8), mode="P")
        image.putpalette(colours)
        indexed.append(image)
    ends = [round(FRAME_MS * (j + 1) / 10) * 10 for j in range(len(FRAMES) - 1)]
    durations = [b - a for a, b in zip([0, *ends[:-1]], ends, strict=True)] + [HOLD_MS]
    path = HERE / f"synthesis-{theme}.gif"
    write_gif(path, indexed, colours, [FIRST_MS, *durations])
    return path


def write_gif(path: Path, frames: list[Any], colours: list[int], durations: list[int]) -> None:
    """Write the frames as a looping GIF, palette entry 255 transparent.

    The first frame, the static panels, stays (disposal 1). Every other frame is drawn over it
    and then taken away (disposal 3, restore to previous): the running map leaves no trail over
    the transparent gaps, and each frame is stored as the rectangle where it differs from the
    static panels. Pillow's own writer cannot be used: it makes the pixels of a frame that equal
    the previous frame's transparent, which shows the static panels under disposal 3. Pillow
    still compresses each rectangle (LZW); this function writes the blocks around them.
    """
    import io

    from PIL import Image

    base = np.asarray(frames[0])
    height, width = base.shape
    out = bytearray(b"GIF89a")
    out += struct.pack("<HHBBB", width, height, 0xF7, 255, 0)  # a global table of 256 colours
    out += bytes(colours)
    out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"  # loop forever
    for i, (frame, ms) in enumerate(zip(frames, durations, strict=True)):
        index = np.asarray(frame)
        if i == 0:
            box, disposal = (0, 0, width, height), 1
        else:
            ys, xs = np.nonzero(index != base)
            box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if xs.size else (0, 0, 1, 1)
            disposal = 3
        x0, y0, x1, y1 = (int(v) for v in box)
        crop = Image.fromarray(np.ascontiguousarray(index[y0:y1, x0:x1]), mode="P")
        crop.putpalette(colours)
        encoded = io.BytesIO()
        crop.save(encoded, format="GIF", optimize=False, interlace=False)
        out += b"\x21\xf9\x04" + bytes([disposal << 2 | 1]) + struct.pack("<H", ms // 10)
        out += b"\xff\x00"  # transparent entry 255, end of block
        out += b"\x2c" + struct.pack("<HHHHB", x0, y0, x1 - x0, y1 - y0, 0)
        out += _image_data(encoded.getvalue())
    out += b"\x3b"
    path.write_bytes(bytes(out))
    _check_gif(path, frames, colours)


def _check_gif(path: Path, frames: list[Any], colours: list[int]) -> None:
    """Decode the GIF with Pillow, which applies the disposals, and stop if a frame differs from
    the one meant: ``write_gif`` relies on Pillow keeping the palette's order when it compresses
    a rectangle, which a later Pillow could change."""
    from PIL import Image, ImageSequence

    palette = np.array(colours, dtype=np.uint8).reshape(-1, 3)
    with Image.open(path) as gif:
        decoded = [np.array(frame.convert("RGBA")) for frame in ImageSequence.Iterator(gif)]
    for i, (frame, got) in enumerate(zip(frames, decoded, strict=True)):
        index = np.asarray(frame)
        meant = np.concatenate([palette[index], np.full((*index.shape, 1), 255, np.uint8)], -1)
        meant[index == 255] = 0
        got[got[..., 3] == 0] = 0
        if not np.array_equal(meant, got):
            sys.exit(
                f"{path.name}: frame {i} decodes differently from the frame meant. Check how "
                "this Pillow writes a one-frame GIF (write_gif, _image_data): palette order, "
                "interlacing."
            )


def _image_data(gif: bytes) -> bytes:
    """The LZW data of the one image of a GIF written by Pillow: its minimum code size and its
    sub-blocks, after the image descriptor and its local colour table, if any."""
    at = 13 + (3 << ((gif[10] & 7) + 1) if gif[10] & 0x80 else 0)
    while gif[at] == 0x21:  # extensions: label, then sub-blocks up to an empty one
        at += 2
        while gif[at]:
            at += gif[at] + 1
        at += 1
    if gif[at] != 0x2C:
        raise ValueError("Pillow wrote no image descriptor where one was expected.")
    flags = gif[at + 9]
    at += 10 + (3 << ((flags & 7) + 1) if flags & 0x80 else 0)
    end = at + 1
    while gif[end]:
        end += gif[end] + 1
    return gif[at : end + 1]


def main() -> None:
    estel.set_default_device("cpu")
    estel.set_default_dtype("float32")
    rows = [make_row("turbulence map", target_map()), make_row("blobs", blobs_map())]
    estel.set_default_dtype(CHECK_DTYPE)
    check = synthesize(CHECK_MAX_ITER)
    if check.n_iter != CHECK_ITER:
        sys.exit(
            f"The check's run, max_iter={CHECK_MAX_ITER}, stopped after {check.n_iter} iterations, "
            f"not {CHECK_ITER}: the evaluations of its line searches changed. Choose the "
            f"max_iter that stops after {CHECK_ITER} iterations again (M-SYN-LBFGS)."
        )
    np.savez_compressed(
        CHECK,
        field=to_numpy(check.field),
        losses=check.losses,
        settings=np.array(json.dumps(defaults(), sort_keys=True)),
    )
    gifs = [make_gif(rows, theme) for theme in THEMES]
    for path in (*gifs, CHECK):
        print(f"{path.relative_to(REPO)}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
