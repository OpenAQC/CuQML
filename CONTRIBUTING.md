# Contributing to CuQML

Thank you for your interest in contributing to CuQML. As in
[CUDA-Q's guide](https://github.com/NVIDIA/cuda-quantum/blob/main/Contributing.md), a
contribution is one of three kinds.

1. **Report a bug, ask for a feature, or point out a problem in the documentation.**
   Open an [issue](https://github.com/OpenAQC/CuQML/issues): from the bug-report or
   feature-request template, or as a blank issue for a problem in the documentation.
   - Read [`docs/known-limits.md`](docs/known-limits.md) and [`docs/api.md`](docs/api.md) first.
     What you hit may be a recorded limit, and `docs/api.md` says what to write instead.
   - For a wrong result, give the CUDA-Q call it should agree with. CuQML is held to CUDA-Q's
     own simulator on the same input.
   - Where CUDA-Q's own simulator gives the same wrong answer, report it to
     [CUDA-Q](https://github.com/NVIDIA/cuda-quantum/issues) as well, and link that report from
     yours.

2. **Share work built on CuQML,** in
   [Discussions](https://github.com/OpenAQC/CuQML/discussions). What people build is the need
   CuQML is built for ([`CLAUDE.md`](CLAUDE.md) §3), where CUDA-Q does not already serve it
   (§2).

3. **Implement a feature or a fix.**
   - Open an issue first, or comment on one, and say you would like to work on it. What needs
     deciding is agreed there, before the work that depends on it.
   - [`CLAUDE.md`](CLAUDE.md) §10 and [`docs/development.md`](docs/development.md) §4 list
     those decisions. Among them are any change to the public surface, to what an existing call
     does, or to the repository's folders.
   - Then follow the steps below.

## Before you start

| Read | For |
|---|---|
| [`CLAUDE.md`](CLAUDE.md) ([`AGENTS.md`](AGENTS.md) is the same text) | the ten rules every change is held to |
| [`docs/development.md`](docs/development.md) | what a change owes: where it goes, what it must leave as it was, decisions, handoff |
| [`docs/procedure.md`](docs/procedure.md) | how a change is verified (Part A) and how a speed is measured (Part B) |
| [`docs/status.md`](docs/status.md) | what is implemented, what is verified, and what is open |

In short, the rules say:
- CuQML complements CUDA-Q and never reinvents it.
- It is verified against CUDA-Q's own simulator, never against a hand-written value.
- Checks under `verify/` are added, never deleted.
- Anything that cannot be honoured raises an error that says what was asked for and what was
  missing.

## Set up

Fork the repository, clone your fork, and make a branch from `main`. Install it from source
with a route of [`README.md` › Install](README.md#install), using that route's
`pip install -e .` line in the clone. Then run these (with `python3` in a CUDA container of
your own):

```bash
python -c "import cuqml"             # builds and registers the two CUDA-Q targets
python verify/build_check.py         # the kernels build and run on this GPU
```

A change to Markdown alone needs none of this. The documentation site needs Python 3.11 or
newer, and only the `doc` extra's packages, as its workflow installs them.
`pip install -e ".[doc]"` would also bring cuqml and torch, which the site does not need.

```bash
python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']['doc']))" > doc.txt
pip install -r doc.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## Making a change

What a change owes is in [`docs/development.md`](docs/development.md) §3. In short:

- **Checks come with it.**
  - A fix comes with a check under `verify/` that fails without the fix. New behaviour comes
    with checks of its own. Each check is held against the CUDA-Q call that means the same
    thing ([`docs/procedure.md`](docs/procedure.md) A9).
  - No check is deleted. A check believed wrong is fixed in place, with the reason beside it.
  - While you work, run your checks and the scripts that cover your change yourself, as
    `python verify/<script>.py`, `build_check.py` first. `docs/procedure.md` A4 lists them.
    There is no pytest suite.
- **Everything else stays as it was.** Apart from the wrong result a fix corrects, or what an
  addition adds, existing calls take the same arguments, return the same results, refuse the
  same things, and run no slower. Any other change to existing behaviour is agreed in the
  issue first.
- **No named workloads.** Nothing under `cuqml/` names a circuit, an algorithm or a benchmark
  ([`CLAUDE.md`](CLAUDE.md) §4).
- **The docs stay true.**
  - `docs/api.md` changes when what a call accepts, returns or refuses changes.
  - `docs/known-limits.md` changes when a limit appears or goes.
  - `docs/how-it-works.md` changes when how the engine works changes.

### Verification

- **Who runs it.** A change to `cuqml/`, `verify/`, the Dockerfile or the pinned versions is
  verified by the whole set of [`docs/procedure.md`](docs/procedure.md) Part A, on a GPU. It is
  run by someone who did not write the change: a freshly started agent, or another person,
  given only `docs/procedure.md` and the commit (A2).
- **The record.** The run is recorded in `docs/status.md` (A6).
- **No GPU?** Say so in the pull request.
- **Speed.** Where a speed is claimed or could move, say in the pull request which paths the
  change touches. The sweeps that cover them are measured again, as Part B says.
- **Markdown alone** needs no run. Its links must resolve. A number that comes from a run, such
  as a benchmark cell or a count of checks, is copied from that run's output and never typed
  by hand. Correcting one means running it again.

## Pull requests

- **Open them against `main`.** The template's checklist follows the rules above. Paste the
  verification run, or say what was not run.
- **The commit message:**
  - records any decision the change was given, in the commit of the change it governs
    (`docs/development.md` §4);
  - names the checks that fail without the change.
  That the checks pass is a claim in a message. The record is the run's row in
  `docs/status.md`.
- **CI** builds and checks the package on every pull request. It builds the documentation site
  on those that touch it.

## License

CuQML is licensed under the [Apache License 2.0](LICENSE), and contributions are accepted under
it. Make sure that you can contribute your work under that license, and that a pull request
introduces no license or patent conflict.

## Releases

These steps are for the repository's authors:
1. Raise `version` in `pyproject.toml`, and merge.
2. Push the tag `v<version>`.
3. `.github/workflows/publish.yml` takes it from there:
   - it checks that the tag names the version;
   - it creates the GitHub release;
   - it builds and attaches the wheel and the sdist;
   - it publishes them to PyPI by trusted publishing.

A version number can never be uploaded to PyPI twice.
