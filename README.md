# daskernel

[DASCore](https://dascore.org) kernels for JAX and PyTorch.

```bash
pip install "daskernel[jax] @ git+https://github.com/DASDAE/daskernel"  # or [pytorch]
```

Requires DASCore's `dev` branch.

```python
import dascore as dc

patch = dc.get_example_patch().set_backend("jax")
pipe = dc.Pipeline().detrend("time").pass_filter(time=(1, 40)).abs()
out = pipe(patch)  # compiled with jax.jit, reused for same-shape patches
```

- Precision follows the data's dtype; cast to float32 for single precision. Loading the backend enables JAX's 64-bit mode process-wide.
- NaN and inf propagate where NumPy raises.
- `patch.experimental.<op>`: new processors with NumPy kernels; no stability promise.
