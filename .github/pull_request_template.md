## Description

<!-- What changes, and why. Link the issue it closes, e.g. "Closes #123". -->

## Checks

<!-- docs/procedure.md says how each is run. Tick what applies, and say why for anything left out. -->

- [ ] The whole `verify/` set passes on a GPU at this branch's tip, run by someone other than
      the author ([procedure.md](https://github.com/OpenAQC/CuQML/blob/main/docs/procedure.md) Part A).
- [ ] New behaviour comes with new checks under `verify/`, held against CUDA-Q's own simulator
      on the same input, not against a hand-written value. No check is deleted; a check
      believed wrong is fixed in place, with the reason beside it.
- [ ] Apart from the wrong result a fix corrects or what an addition adds, existing calls
      take the same arguments, return the same results and refuse the same things, and the
      generic case runs no slower. What cannot be honoured raises, and says
      what was asked for and what was missing.
- [ ] Where speed is claimed or could move, the sweeps that cover the path are measured again
      (procedure.md Part B), each table, CSV file and figure from one run.
- [ ] `docs/api.md`, `docs/known-limits.md` and `docs/status.md` say what is true after this change.
- [ ] Nothing under `cuqml/` names a circuit, an algorithm or a benchmark.

## Verification

<!-- The verify/ run: each script's exit code and rows ok / failed, with the GPU and the
     CUDA-Q and torch versions it ran on. For a speed claim, the sweep and its cells. -->
