# API Reference

The API reference is generated from package docstrings with mkdocstrings.

- [Solvers](solvers.md) — dispersion solvers, root options, branch tracing,
  and polarization diagnostics.
- [Models](models.md) — susceptibility model classes.
- [Diagnostics](diagnostics.md) — wave vectors, normalization, roots, branches,
  special functions, and base interfaces.

The public package namespace is imported with:

```python
import hado
```

Most users interact with `Wave`, `Normalization`, a `Species` model, a
`DispersionSolver`, and the returned `RootResult`, `Seed`, and `Branch`
objects.
