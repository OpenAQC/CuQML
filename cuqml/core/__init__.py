"""Simulation core: turns a CUDA-Q gate queue into a fused, differentiable circuit.

Internal. Nothing here is part of the public API — cuqml is a CUDA-Q backend, not a
circuit-building framework, so users write `@cudaq.kernel` and never import from here.
"""
