| Target | Backend | Loss after 100 iterations: median (smallest to largest of 5) | Iterations | Evaluations | CPU time without compilation, s | Compilation, s |
| --- | --- | --- | --- | --- | --- | --- |
| turbulence map 0, 64 × 64, J = 4 | PyTorch | 0.426 (0.355 to 0.452) | 100 to 100 | 104 to 105 | 2.4 (2.4 to 2.5) | – |
| turbulence map 0, 64 × 64, J = 4 | JAX | 0.367 (0.289 to 0.538) | 100 to 100 | 102 to 105 | 1.7 (1.7 to 1.8) | 14.2 |
| turbulence map 1, 64 × 64, J = 4 | PyTorch | 0.5 (0.46 to 0.548) | 100 to 100 | 104 to 105 | 2.2 (2.2 to 2.3) | – |
| turbulence map 1, 64 × 64, J = 4 | JAX | 0.49 (0.424 to 0.635) | 100 to 100 | 102 to 104 | 1.7 (1.6 to 1.8) | 15.0 |
| lognormal sky, nside 16, J = 3 | PyTorch | 0.313 (0.273 to 0.495) | 100 to 100 | 108 to 112 | 15.3 (15.0 to 16.0) | – |
| lognormal sky, nside 16, J = 3 | JAX | 0.233 (0.123 to 0.55) | 100 to 100 | 109 to 114 | 2.3 (2.1 to 2.4) | 13.3 |
