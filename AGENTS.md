# HADO Agent Instructions

HADO is a modern Python port of the PDPY plasma dispersion relation solver.
All documentation, code, comments, commit messages, and issues must be written in English.

## Priorities

1. Physics and mathematics validity.
2. Clean, extensible API design.
3. Simple interactive usage through marimo/molab notebooks.
4. Performance improvements only after correctness and profiling justify them.

## Project Layout

- `src/hado/` — new implementation.
- `tests/` — physics, mathematics, and API validation tests.
- `examples/` — plotting scripts and generated validation figures.
- `notebooks/` — marimo/molab explorer notebooks.
- `.agents/skills/` — repository-local agent skills, including `hado-marimo`.
- `reference/pdpy/` — original upstream implementation kept locally as a reference.
  It has its own Git history and is ignored by this repository.

## Development Commands

Run tests with:

```bash
python3 -m pytest
```

Format and lint Python before any commit:

```bash
ruff format src tests examples
ruff check src tests examples
```

The package is installed in editable mode for local development with:

```bash
python3 -m pip install -e ".[dev]"
```

## Coding Style

- Target Python 3.10 or newer.
- Use NumPy/SciPy for numerical work and stable special functions.
- Keep susceptibility models immutable parameter objects that implement
  `Species.prepare(...)` and return `PreparedScalar` or `PreparedTensor`.
- Separate wave-vector preparation from frequency evaluation so root finders do
  not repeat Bessel sums or quadrature unnecessarily.
- Add direct susceptibility tests and full-solver known-root tests when adding
  or changing physics models.
- Use English for all text.
- Use GitHub-compatible math syntax in Markdown and docstrings:
  - inline math: `$...$`, or `` $`...`$ `` when underscores or backticks make
    plain dollar math ambiguous,
  - display math: fenced code blocks tagged `math`.
- Keep Markdown human-friendly with clear headings, indentation, and line breaks.

## Git Workflow

Follow the repository owner's rules from `~/pic-nix/AGENTS.md`:

- **Never commit or push without explicit approval.**
  - A clear affirmative phrase such as "yes", "do it", "commit", or "push" is
    required before acting.
  - "yes" to a commit proposal means commit only, not push.
  - Push requires a separate explicit request.
  - Do not assume push permission from earlier approvals in the session.
  - Silence, a description of changes, or "looks good" is not approval.
- Before committing, show the planned commit message and ask "Ready to commit?",
  then wait for an explicit yes.
- Ask the user before creating new files that should be committed.
- Check the current branch before starting work.
- Follow the branch structure from `~/pic-nix/AGENTS.md`: `main` is stable,
  `develop` is the next-release integration branch, focused work uses
  `feature/*`, and research or risky multi-step work uses `experimental/*`.
- CI runs automatically on `main` and `develop` and on pull requests targeting
  them. Run CI on an experimental branch manually when it should be green.
- Do not rebase or rewrite history unless explicitly instructed.
- Do not push directly to `main` or `develop` unless explicitly instructed.

## Claude Code Compatibility

`CLAUDE.md` is a symbolic link to this file so both OpenCode/Codex-style agents and
Claude Code read the same project instructions.
