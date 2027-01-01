# Development

## Environment

HADO is managed with [`uv`](https://docs.astral.sh/uv/). Sync the development
environment and run the tests:

```bash
uv sync
uv run pytest
```

The `dev` dependency group includes pytest, marimo, matplotlib, and Ruff.

## Code quality

Before committing changes, run:

```bash
ruff format src tests examples notebooks
ruff check src tests examples notebooks
uv run pytest
```

For the marimo explorer:

```bash
uv run marimo check notebooks/explorer.py
uv run notebooks/explorer.py
```

## Documentation

Documentation uses MkDocs with Material and mkdocstrings. Install the `docs`
dependency group and build strictly:

```bash
uv sync --group docs
uv run mkdocs serve
uv run mkdocs build --strict
```

The GitHub Actions documentation workflow validates pull requests and deploys
`main` to GitHub Pages.

## Repository layout

- `src/hado/` — package implementation.
- `tests/` — physics, mathematics, and API validation tests.
- `examples/` — plotting scripts and generated validation figures.
- `notebooks/` — marimo/molab explorer notebooks.
- `docs/` — MkDocs documentation.
- `.agents/skills/` — repository-local agent skills, including
  `hado-marimo`.
- `reference/pdpy/` — original upstream implementation kept locally as a
  reference; ignored by this repository.

## Coding guidelines

- Write all documentation, code, comments, commit messages, and issues in
  English.
- Prioritize physics and mathematics validity, then clean extensible API
  design, then performance.
- Keep susceptibility models as immutable parameter objects implementing
  `Species.prepare(...)` and returning `PreparedScalar` or `PreparedTensor`.
- Separate wave-vector preparation from frequency evaluation so root finders
  do not repeat Bessel sums or quadrature unnecessarily.
- Add direct susceptibility tests and full-solver known-root tests when
  adding or changing physics models.
- Use GitHub-compatible math syntax in Markdown and docstrings:
  - inline math: `$...$`,
  - display math: fenced code blocks tagged `math`.
- Follow `AGENTS.md` for repository workflow rules, including commit and push
  approval requirements.

## Packaging checks

```bash
uv lock --check
uv build
```

The package declares support for Python 3.10 and newer and depends only on
NumPy and SciPy at runtime.
