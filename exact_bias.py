"""The expected joint spectrum of open films over the true one, without drawing any film.

For an open film cut from a periodic one, each mode of the long film goes through the estimator on its
own, and the estimator is a product over the blocks: the expectation is a sum over the modes of the
density times one response per block. The bin that is low-pass in both blocks is left out (its window
leaves the mean out, which is not a product). Borders and bins: those of ESTEL's oracle.

    python exact_bias.py
"""

import numpy as np

from estel._spec import spectra

N = 32


def response(n_axes, longer, cropped):
    """``(7, modes)``: the mean of |band map|^2 over the pixels kept, over the norm of the bin, for a
    wave of each frequency of an axis (or a square) ``longer`` times longer; and the frequencies."""
    shape = (N,) * n_axes
    joint = spectra.spec_spectrum_bins_frequency_tensor_prod((N,) * 3, (2, 1), (3, 3))["blocks"][2 - n_axes]
    assert joint["joint_windows"].shape == (7, *shape)
    f = np.fft.fftfreq(N * longer)
    if n_axes == 1:
        waves = np.exp(2j * np.pi * f[:, None] * np.arange(N))
        hat = np.fft.fft(waves, axis=1, norm="ortho")
        out = []
        for window, border, norm in zip(joint["joint_windows"], joint["joint_borders"], joint["joint_norm"]):
            band = np.fft.ifft(hat * np.sqrt(window), axis=1, norm="ortho")
            kept = band[:, border : N - border] if cropped else band
            out.append(N * (np.abs(kept) ** 2).mean(1) / norm)
        return np.array(out), f
    assert longer == 1 and not cropped  # space stays periodic here
    return joint["joint_windows"].reshape(7, -1) / joint["joint_norm"][:, None], f


def law(beta, f0, fx, ft, speed=1.0):
    kx, ky, w = np.meshgrid(fx, fx, ft, indexing="ij", sparse=True)
    return (f0**2 + kx**2 + ky**2 + (w + speed * kx) ** 2) ** (-beta / 2)


if __name__ == "__main__":
    space, fx = response(2, 1, False)
    print("open in time, space periodic; expected over true, joint bins (space, time)")
    for longer, f0 in ((2, 1 / 64), (4, 1 / 128), (8, 1 / 256), (16, 1 / 512)):
        in_time, ft = response(1, longer, True)
        # the true value: the average of the density over the window, on the modes of the long film
        bins = spectra.spec_spectrum_bins_frequency_tensor_prod((N, N, N * longer), (2, 1), (3, 3))
        true_windows = bins["blocks"][1]["joint_windows"]
        true_windows = true_windows / true_windows.sum(1, keepdims=True)
        for beta in (3, 4, 5):
            power = law(beta, f0, fx, ft).reshape(-1, len(ft))
            found = np.einsum("am,mt,bt->ab", space, power, in_time) / longer / N
            true = np.einsum("am,mt,bt->ab", space, power, true_windows)
            ratio = found / true
            others = ratio[1:, 1:]
            print(f"  {longer:2d} times longer, flat below 1/{round(1 / f0)}, beta {beta}: low in space, "
                  f"highest in time {ratio[0, 6]:.3g}; the bins low in neither {others.min():.3g} to "
                  f"{others.max():.3g}")
