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

The GitHub Actions documentation workflow validates pull requests and pushes to
`develop`, and deploys only `main` to GitHub Pages.

## Branch workflow

- `main` contains stable releases.
- `develop` is the integration branch for the next release.
- `feature/*` branches contain focused changes branched from `develop`, or
  individual steps of an `experimental/*` branch.
- `experimental/*` branches contain research and risky multi-step work.

CI runs automatically on `main`, `develop`, and pull requests targeting them.
For experimental branches, run CI manually when the branch is expected to be
green:

```bash
gh workflow run ci --ref experimental/<topic>
```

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
