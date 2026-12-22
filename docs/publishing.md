# Publishing workflow

<div align="justify">

This guide describes how changes are prepared, reviewed and published.

## Branches

- `main` always contains working, documented content.
- Develop each change on a short-lived branch named `<type>/<short-description>`, where the type is `feature`, `fix`, `docs` or `chore`; for example, `feature/pairs-trading-backtest`.

## Commits

- Write commit messages in English, in the imperative mood, with a concise summary line of no more than about 72 characters: `Add pairs trading backtest`, `Fix look-ahead bias in signal lag`.
- Keep each commit focused on a single logical change.
- Before committing, review `git status` and `git diff`, and stage only the files relevant to the change.

## Documents

- Justify the prose: wrap the text after the title in `<div align="justify">` and `</div>`, with a blank line after the opening tag and before the closing tag, so that the Markdown inside is still parsed. Notebooks keep plain Markdown, because Jupyter's style sheet sets the alignment of their paragraphs.
- State the alignment of every table column (`:---`, `---:`), because cells would otherwise inherit the justification.
- In the formulas of Markdown files, write named commands (`\thinspace`, `\lbrace`, `\Vert`, `\cr`, `\ast`) instead of an asterisk or of a backslash followed by a punctuation mark (`\,`, `\{`, `\|`): GitHub parses the Markdown first and would alter them. For the same reason a subscript after a bracket needs spaces around the underscore (`\text{ES} _ t`). Avoid formulas that open right after a hyphen or end with a bracket just before another one (`$f(x)$)`), and matrix environments: GitHub left them as plain text.
- [`test_documentation.py`](../tests/backtest_engine/test_documentation.py) checks these rules, the relative links and the formulas of the notebooks.

## Pull requests

- Merge into `main` through a pull request that explains what changed, why, and how it was verified.
- Report the commands actually run and their outcomes, and flag any check that could not be performed.

## Pre-publication checklist

- [ ] No API keys, tokens, passwords, personal data, confidential data or session transcripts are included.
- [ ] Credentials are read from environment variables, and any `.env.example` file contains placeholder values only.
- [ ] Notebooks have been restarted and run from top to bottom, and sensitive or oversized outputs have been cleared.
- [ ] The project README is complete and the catalogue in the main README is up to date.
- [ ] Reused code is credited and compatible with the MIT License.

</div>
