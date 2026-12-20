"""Segmentation fault in XLA:CPU's YNNPACK fusion (jaxlib 0.10.2, x86-64, AMD EPYC 7763).

The float32 product of two arrays of rank 7, summed over one axis, crashes on its first call when
run on an AMD EPYC 7763 (Zen 3, AVX2, no AVX-512; GitHub's ubuntu-latest runners), in a thread of
XLA's CPU pool:

    slinky::internal::can_fuse<slinky::buffer<void const, 8ul>>
    slinky::fuse_contiguous_dims<slinky::buffer<void const, 8ul>>
    ynn::(anonymous namespace)::make_transpose_impl(int, std::vector<int>)
    slinky::evaluate / ynn_invoke_runtime
    xla::cpu::YnnFusionThunk::YnnExecutable::Invoke
    xla::cpu::YnnFusionThunk::Execute
    Eigen::ThreadPoolTempl<tsl::thread::EigenEnvironment>::WorkerLoop

It passes on the other CPUs tried (AMD EPYC 9V45 and 9V74, Intel Xeon 8370C, 8573C, 6975P-C and
6973P-C), with XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type= (YNN fusion off), and with
jax/jaxlib 0.12.0.1. On the EPYC 7763 it also crashes at rank 8, with dimension 1 of 42 or 70, and
summed over axis 1 or 3; it passes with x + y, x - y or x * x instead of x * y, at rank 6 or less,
without a dimension of size 1, with a last dimension of 1, summed over the last axis, in float64,
and when the arrays are too small for XLA to form the YNN fusion (dimension 1 of 10).
Imports only jax and NumPy.

    python repro_ynn_segv.py
"""

import jax
import numpy as np

shape = (2, 21, 4, 4, 4, 1, 2)
rng = np.random.default_rng(0)
x, y = (rng.standard_normal(shape, dtype=np.float32) for _ in range(2))
f = jax.jit(lambda a, b: (a * b).sum(axis=4))
print("jax", jax.__version__, "- YNN fusions:", f.lower(x, y).compile().as_text().count("__ynn_fusion"), flush=True)
print(f(x, y).block_until_ready().shape)
