"""Segmentation fault in XLA:CPU's YNNPACK fusion (jaxlib 0.10.2, x86-64, AMD EPYC 7763).

A float32 product of two rank-8 arrays, summed over one axis, crashes when run on an AMD EPYC 7763
(Zen 3, AVX2, no AVX-512; GitHub's ubuntu-latest runners), in a thread of XLA's CPU pool:

    slinky::internal::can_fuse<slinky::buffer<void const, 8ul>>
    slinky::fuse_contiguous_dims<slinky::buffer<void const, 8ul>>
    ynn::(anonymous namespace)::make_transpose_impl(int, std::vector<int>)
    slinky::evaluate / ynn_invoke_runtime
    xla::cpu::YnnFusionThunk::YnnExecutable::Invoke
    xla::cpu::YnnFusionThunk::Execute
    Eigen::ThreadPoolTempl<tsl::thread::EigenEnvironment>::WorkerLoop

It passes on the other CPUs tried (AMD EPYC 9V45 and 9V74, Intel Xeon 8370C, 8573C, 6975P-C and
6973P-C), with XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type= (YNN fusion off), and with
jax/jaxlib 0.12.0.1. Imports only jax and NumPy.

    python repro_ynn_segv.py
"""

import jax
import numpy as np

shape = (2, 42, 4, 4, 1, 4, 1, 2)
x = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
f = jax.jit(lambda a, b: (a * b).sum(axis=5))
print("jax", jax.__version__, "- YNN fusions:", f.lower(x, x).compile().as_text().count("__ynn_fusion"), flush=True)
print(f(x, x).block_until_ready().shape)
