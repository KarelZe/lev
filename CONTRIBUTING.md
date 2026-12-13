# Contributing

Bug reports, benchmark results from your hardware and pull requests are welcome.

## Setup

```bash
uv sync
uv run maturin develop --release
```

Rebuild with `maturin develop --release` after every Rust change, or pytest still runs the old extension.

## Tests and style

```bash
uv run pytest tests/
cargo test
prek run --all-files
```

## Performance changes

Speed is the main design goal, so performance PRs follow a fixed loop: pin a baseline, change one thing, re-measure on the same machine, and keep the change only if it wins by more than noise. The steps and the benchmark scripts are described in [AGENTS.md](AGENTS.md#performance-workflow). Please include before and after numbers in the PR.

## Pull requests

- Keep each PR to one change and add tests for changed code paths.
- PRs are squash-merged, so the PR title becomes the commit message. It must follow [Conventional Commits](https://www.conventionalcommits.org/) with a trailing emoji, for example `fix: handle empty strings 🐛` or `perf: ... ⚡`.
- Update `docs/` and `README.md` when behavior or the API changes.
