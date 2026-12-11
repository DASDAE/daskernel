# daskernel

- Follow DASCore's conventions for code, tests and docs: `.agents/conventions.md` in a DASCore checkout. Keep Markdown prose unwrapped.
- The contract daskernel implements is DASCore's kernel contract, in `dascore/docs/notes/interfaces.qmd` ("Stability"). A kernel takes exactly the keys `scripts/_baselines/plans.tsv` lists for its operation, each as an optional keyword, and returns the dtype NumPy's kernel gives.
- One namespace per array library (`daskernel.jax`); importing one never imports another library. Compile-cache and fallback logic stays library-neutral in `daskernel/_compile.py`.
- Develop against DASCore's `dev` branch in a uv environment: `uv venv --python 3.13 .venv`, then `uv pip install -e <dascore checkout>[test] -e .[jax,test]`.

## Checks

The conformance tests run DASCore's own calls, read from the DASCore checkout installed editable as above; with DASCore installed from a wheel they skip and coverage falls short.

```bash
python -m pytest tests -n 4 --cov daskernel --cov-report term-missing
pre-commit run --all-files
```

Coverage must stay at 100%.
