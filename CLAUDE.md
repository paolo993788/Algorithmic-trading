# Algorithmic Trading

Repository of scripts and notebooks on algorithmic trading: strategy research, backtesting, execution costs and the statistics of performance evaluation.

## Organization

- Read the main README and the documentation of the folder you are working in.
- Place each project in `scripts/<project_name>/` with its own README; use descriptive snake_case names.
- Keep notebooks in `notebooks/`, tests in `tests/`, and small synthetic or publicly redistributable data in `data/examples/`.
- In a package keep one module for each topic, `data/` for the sources, `charts/` for everything that draws. The tests mirror the modules.
- A notebook cell takes one step. Calculations go in the module of the topic, figures in the module of `charts/` with the name of the notebook, and neither is defined in a cell.
- Write generated results to `outputs/`, creating the folder if it does not exist.
- Use paths relative to the repository root; never use absolute personal paths.
- Write documentation, code comments and commit messages in clear, professional English, and keep naming consistent with the existing code.

## Code and verification

- Respect the language of each project. Do not introduce frameworks or dependencies without a concrete need.
- Lay out the Python code with `ruff check --fix .` and `ruff format .` (settings in `ruff.toml`, version in `requirements-lock.txt`).
- With the first script, document the language version and create the appropriate dependency file if external packages are required.
- Document purpose, inputs, outputs and the exact run command using `docs/script-template.md`.
- State the strategy rules, signal timing, execution lag, transaction-cost assumptions, parameter values and the sources used.
- Prevent look-ahead bias: signals may use only information available before the trade, and tests must check it.
- Separate in-sample and out-of-sample periods, count every configuration tried, and report overfitting diagnostics where relevant.
- Fix and document the random seed of every simulation or bootstrap.
- Commit market data only when its license allows redistribution; otherwise, provide a download script and document the source.
- Run the relevant available checks and report the actual commands and outcomes. Never state that tests passed if they were not run.
- CI (`.github/workflows/ci.yml`) runs `ruff check .`, `ruff format --diff .`, `python -m pytest tests/backtest_engine`, the standalone C++ tests (with sanitizers) and every notebook offline on synthetic data; run the relevant checks locally before pushing, and each project documents its own additional checks.
- Update the catalogue in the main README whenever you add a script or notebook.

## Publishing

- Follow `docs/publishing.md` for branches, commits and pull requests.
- Review `git status` and the diff before committing, and stage only the files relevant to the change.
- Never commit API keys, tokens, passwords, personal data, confidential data or session transcripts.
- Use environment variables for credentials; any `.env.example` file must contain placeholder values only.
- Keep the existing MIT license and credit the sources of any reused code.
