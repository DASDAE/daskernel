# daskernel

- Docs, comments, docstrings and PR text: extremely concise. Cut every word that isn't needed.
- Follow DASCore's `.agents/conventions.md`. Unwrapped Markdown.
- Kernels follow DASCore's kernel contract (`interfaces.qmd`); plan keys from `plans.tsv`, each optional.
- One namespace per library; `_compile.py` stays library-neutral.
- No kernel for an op that would run on NumPy; NumPy only for host-side constants. Decline per processor with `register_kernel(..., accepts=)`.
- Exception: `daskernel.experimental` holds new processors (`patch.experimental.<op>`), each with a NumPy reference `numpy_kernel`.
- Dev env: uv venv with DASCore `dev` installed editable, then CPU torch, then `-e .[jax,pytorch,test]`.

```bash
python -m pytest tests -n 4 --cov daskernel --cov-report term-missing  # 100%
pre-commit run --all-files
```
