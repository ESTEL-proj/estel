| Target | Backend | Loss after 100 iterations: median (smallest to largest of 5) | Iterations | Evaluations | CPU time without compilation, s | Compilation, s | Total, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| turbulence map 0, 64 × 64, J = 4 | PyTorch | 0.338 (0.265 to 0.377) | 100 to 100 | 103 to 105 | 1.7 (1.7 to 1.8) | – | 1.7 |
| turbulence map 0, 64 × 64, J = 4 | JAX | 0.306 (0.202 to 0.388) | 100 to 100 | 102 to 104 | 1.4 (1.3 to 1.5) | 12.5 | 13.8 |
| turbulence map 1, 64 × 64, J = 4 | PyTorch | 0.433 (0.323 to 0.47) | 100 to 100 | 104 to 107 | 1.8 (1.8 to 1.8) | – | 1.8 |
| turbulence map 1, 64 × 64, J = 4 | JAX | 0.377 (0.364 to 0.543) | 100 to 100 | 103 to 104 | 1.3 (1.3 to 1.4) | 11.9 | 13.3 |
| lognormal sky, nside 16, J = 3 | PyTorch | 0.244 (0.173 to 0.448) | 100 to 100 | 107 to 111 | 14.7 (14.6 to 14.8) | – | 14.7 |
| lognormal sky, nside 16, J = 3 | JAX | 0.196 (0.0759 to 0.494) | 100 to 100 | 108 to 115 | 1.7 (1.7 to 2.0) | 10.9 | 12.8 |

The same starts on both backends (`init=`), float64, 5 starts: smallest to largest.

| Target | Loss, JAX / PyTorch, iteration 1 | Loss, JAX / PyTorch, iteration 10 | Loss, JAX / PyTorch, iteration 30 | Loss, JAX / PyTorch, iteration 100 | Distance of the fields, two backends | two starts, PyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| turbulence map 0, 64 × 64 | 1.11 to 1.11 | 0.97 to 1.31 | 0.96 to 1.02 | 0.92 to 1.01 | 0.23 to 0.33 | 1.34 to 1.57 |
| turbulence map 1, 64 × 64 | 1.09 to 1.10 | 0.99 to 1.10 | 0.93 to 1.07 | 0.90 to 1.05 | 0.22 to 0.44 | 1.37 to 1.53 |
| lognormal sky, nside 16 | 0.80 to 1.11 | 0.73 to 1.40 | 0.89 to 1.02 | 0.68 to 1.25 | 0.19 to 0.55 | 1.12 to 1.61 |
