"""``plot.nyquist_filter``: what the pre-filter of the syntheses removes from 2D data (register card
LF11; the successor of the ``plot=True`` of STL's ``apply_nyquist_filter``, which drew the
transform of the field before the filter)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..backend import _registry
from ..data._cartesian import Data2D
from ..synthesis._init import kept_modes_2d
from ._figures import import_pyplot

if TYPE_CHECKING:
    import matplotlib.figure


def nyquist_filter(
    data: Data2D, *, channel: int = 0, batch: int | None = None
) -> matplotlib.figure.Figure:
    """The pre-filter of the 2D syntheses, shown on ``data`` (maths.md M-SYN-NYQ): the power of
    each Fourier mode before and after it, against the two frequencies, in cycles per pixel.

    The filter keeps the modes within 1/2 cycle per pixel, the circle drawn, and removes the
    others, left blank on the right. The title gives the part of the variance that it removes. A
    synthesis filters its running fields, not its target: this figure says how much of a map lies
    where no synthesis has power.

    It needs matplotlib, an optional dependency: ``pip install 'estel[plot]'``.

    Parameters
    ----------
    data : Data2D
        2D data without missing pixels.
    channel : int
        The channel shown.
    batch : int or None
        One element of the batch; by default, the mean power over the batch.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, managed by pyplot: ``plt.show()`` displays it, ``plt.close(figure)`` frees it.
    """
    if not isinstance(data, Data2D):
        raise TypeError(
            "plot.nyquist_filter: pass estel.Data2D, the only data whose syntheses have a "
            f"pre-filter; got {type(data).__name__}."
        )
    if data.mask is not None:
        raise ValueError(
            "plot.nyquist_filter: these data have missing pixels, and a Fourier transform needs "
            "every pixel. Fill them, or pass a part of the map without any."
        )
    chosen = (("channel", channel, data.n_channels), ("batch", batch, data.n_batch))
    for name, value, size in chosen:
        if value is not None and not 0 <= value < size:
            raise IndexError(
                f"plot.nyquist_filter({name}={value}): the data have {size}; pass a position "
                f"between 0 and {size - 1}."
            )
    backend = _registry.backend_named(data.backend)
    maps = np.asarray(backend.to_numpy(data.array), dtype=np.float64)[:, channel]
    maps = maps if batch is None else maps[batch : batch + 1]
    n1, n2 = maps.shape[-2:]
    kept = np.fft.fftshift(kept_modes_2d(backend, data))
    power = np.mean(np.abs(np.fft.fftshift(np.fft.fft2(maps), axes=(-2, -1))) ** 2, axis=0)
    power = power / (n1 * n2)
    f1, f2 = (np.fft.fftshift(np.fft.fftfreq(n)) for n in (n1, n2))
    mean = (f1[:, None] == 0) & (f2[None, :] == 0)
    variance = float(power[~mean].sum())
    removed = float(power[~kept].sum()) / variance if variance > 0 else 0.0
    # A mode without power, as the mean of centred data can be, has no colour on this scale.
    before = np.where(power > 0, power, np.nan)
    after = np.where(kept, before, np.nan)

    plt = import_pyplot("nyquist_filter")
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle

    figure, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(9, 4.2), layout="constrained"
    )
    shown = before[~mean & np.isfinite(before)]
    norm = LogNorm(shown.min(), shown.max()) if shown.size and shown.min() < shown.max() else None
    # The centre of a pixel of the image is the frequency of its mode.
    half1, half2 = 0.5 / n1, 0.5 / n2
    extent = (f2[0] - half2, f2[-1] + half2, f1[0] - half1, f1[-1] + half1)
    for axis, image, title in zip(axes, (before, after), ("before", "after"), strict=True):
        drawn = axis.imshow(image, origin="lower", extent=extent, norm=norm, cmap="Blues")
        axis.add_patch(Circle((0, 0), 0.5, fill=False, color="0.25", linewidth=1))
        axis.set_title(f"{title} the pre-filter", fontsize=10)
        axis.set_xlabel("frequency along the axis 2 (cycles per pixel)")
    axes[0].set_ylabel("frequency along the axis 1 (cycles per pixel)")
    figure.colorbar(drawn, ax=axes, label="power per mode [data²]")
    figure.suptitle(
        f"Pre-filter of the syntheses, channel {channel}: {100 * removed:.2g} % of the variance "
        "removed",
        fontsize=11,
    )
    result: matplotlib.figure.Figure = figure
    return result
