# Continuous integration and contributor kit (for the 1.2 documents)

New files:

- `.github/workflows/ci.yml`: on every pull request, on pushes to `main` and on demand. GitHub-hosted `windows-latest`
  only (no self-hosted runner, so fork pull requests never run on a private machine), `pull_request` event (no
  secrets, read-only token), `contents: read`. Same llvm-mingw archive and SHA-256 check as the release workflow.
  Steps: PowerShell parse check of every `*.ps1`; compile check of every `*.py`; build of `nc`, `xf_expfile2` and the
  CPU-only tests; `t_cpucheck` (report mode, and the simulated `lack:avx2` that must stop at the check), `t_tok`,
  `t_npzw` + `tests/t_npzw.py`, `t_server`, `t_vision`, `t_workspace`, `t_load --no-real` (with the tiny checkpoint of
  `ref/make_tiny.py` for its part 6), `t_placement`, `t_avx2`, `t_compact --no-real`, `xf_expfile2 selftest`;
  `ref/ncref.py --selftest` and a short generation on a `make_tiny.py` checkpoint; the chat-page relay against the mock
  engine (`tests/test_relay.py`); every option printed by `nc help` must appear in `docs/USAGE.md`.
- `.github/undocumented-options.txt`: the 61 options of `nc help` that `docs/USAGE.md` does not describe today. The CI
  fails on any other undocumented option and prints a notice when one of the listed ones becomes documented. Whoever
  documents them should delete their lines (goal: an empty list).
- `CONTRIBUTING.md`, `SECURITY.md`, `.github/ISSUE_TEMPLATE/{bug,hardware,divergence,config}.yml`,
  `.github/pull_request_template.md`.

For README / CHANGELOG: "Pull requests are checked by a CI job that builds the engine and runs the tests that need
neither a GPU nor the model; see CONTRIBUTING.md for the GPU and real-model checks and the exactness rule."
Suggested README links: CONTRIBUTING.md, SECURITY.md.

The private reporting route in SECURITY.md ("Report a vulnerability" in the Security tab) only exists once private
vulnerability reporting is turned on in the repository settings.
