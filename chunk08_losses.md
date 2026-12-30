| Target | Backend | Loss after 100 iterations: median (smallest to largest of 5) | Iterations | Evaluations | CPU time without compilation, s | Compilation, s | Total, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| turbulence map 0, 64 × 64, J = 4 | PyTorch | 0.426 (0.355 to 0.452) | 100 to 100 | 104 to 105 | 2.4 (2.4 to 2.5) | – | 2.4 |
| turbulence map 0, 64 × 64, J = 4 | JAX | 0.367 (0.289 to 0.538) | 100 to 100 | 102 to 105 | 1.7 (1.7 to 1.8) | 14.2 | 15.9 |
| turbulence map 1, 64 × 64, J = 4 | PyTorch | 0.5 (0.46 to 0.548) | 100 to 100 | 104 to 105 | 2.2 (2.2 to 2.3) | – | 2.2 |
| turbulence map 1, 64 × 64, J = 4 | JAX | 0.49 (0.424 to 0.635) | 100 to 100 | 102 to 104 | 1.7 (1.6 to 1.8) | 15.0 | 16.7 |
| lognormal sky, nside 16, J = 3 | PyTorch | 0.313 (0.273 to 0.495) | 100 to 100 | 108 to 112 | 15.3 (15.0 to 16.0) | – | 15.3 |
| lognormal sky, nside 16, J = 3 | JAX | 0.233 (0.123 to 0.55) | 100 to 100 | 109 to 114 | 2.3 (2.1 to 2.4) | 13.3 | 15.8 |

The same starts on both backends (`init=`), float64, 5 starts: smallest to largest.

| Target | Loss, JAX / PyTorch, iteration 1 | Loss, JAX / PyTorch, iteration 10 | Loss, JAX / PyTorch, iteration 30 | Loss, JAX / PyTorch, iteration 100 | Distance of the fields, two backends | two starts, PyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| turbulence map 0, 64 × 64 | 1.11 to 1.11 | 0.76 to 1.10 | 0.97 to 1.06 | 0.82 to 1.19 | 0.42 to 0.69 | 1.37 to 1.51 |
| turbulence map 1, 64 × 64 | 1.09 to 1.10 | 0.97 to 1.20 | 0.92 to 1.04 | 0.64 to 1.00 | 0.26 to 0.77 | 1.38 to 1.53 |
| lognormal sky, nside 16 | 0.79 to 1.06 | 0.81 to 1.19 | 0.86 to 1.36 | 0.77 to 1.26 | 0.28 to 0.47 | 1.13 to 1.64 |
