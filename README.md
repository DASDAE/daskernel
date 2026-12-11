# daskernel

Kernels for [DASCore](https://dascore.org)'s patch operations on array libraries other than NumPy.

Each library has a namespace that registers a DASCore array backend under its own name and the kernels that backend runs. `daskernel.jax` is the first; `daskernel.pytorch` and `daskernel.cupy` are planned. DASCore finds a namespace through its `dascore.kernels` entry point the first time the backend is named, so you never import it yourself. Importing `daskernel` imports no array library.

## Install

daskernel needs DASCore's `dev` branch until DASCore's next release:

```bash
pip install "dascore @ git+https://github.com/DASDAE/dascore@dev"
pip install "daskernel[jax] @ git+https://github.com/DASDAE/daskernel"
```

## Use

Put a patch on the `jax` backend. Operations run on JAX and give the dtypes they give on NumPy:

```python
import dascore as dc

patch = dc.get_example_patch().set_backend("jax")
out = patch.detrend("time").taper(time=0.05).pass_filter(time=(None, 10))
```

A `dc.Pipeline` hands its run of operations to the backend, which compiles each run of consecutive operations with a daskernel kernel as one function with `jax.jit`, and reuses it for patches of the same shape, dtype and device:

```python
pipe = dc.Pipeline().detrend("time").taper(time=0.05).pass_filter(time=(1, 40)).abs()
out = pipe(patch)
```

A lazy spool computes each chunk the same way:

```python
spool = dc.spool("path/to/files").set_backend("lazy[jax]")
out = spool[0].pass_filter(time=(None, 10)).abs().load()
```

JAX kernels so far: `abs`, `real`, `imag`, `angle`, `conj`, `detrend`, `taper`, `pass_filter`, `dft` and `idft`. Other operations run DASCore's own kernel, or go through NumPy, between the compiled runs.

## Precision

Precision follows the data's dtype: float64 data stay float64 and float32 data stay float32. For single precision, cast the data to float32 before putting them on the backend. Importing the backend, which DASCore does the first time `jax` is named, turns on JAX's 64-bit mode (`jax_enable_x64`) for the whole process, so other JAX code in it gets 64-bit defaults too.

## Non-finite values

The kernels do not check their data: NaN and infinities propagate where NumPy or SciPy raise for them, as for an infinity in a linear detrend. A linear detrend of values near float64's largest also overflows to NaN where SciPy's does not.
