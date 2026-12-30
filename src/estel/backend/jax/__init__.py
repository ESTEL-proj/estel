"""The experimental JAX backend of the L0 contract (from P1; reference, §2.2.5; transfer document,
Part II, §12.3).

The implementation lives in a private module: ``_primitives.JaxBackend`` implements
:class:`estel.backend._protocol.Backend`. Nothing here is public; the backend is reached
through the protocol. It is opt-in (``pip install estel[jax]``) and not covered by the 1.0.0
guarantees. Its L-BFGS is optax's, in ``_optim`` (LF1; reference, §10.3.3).
"""
