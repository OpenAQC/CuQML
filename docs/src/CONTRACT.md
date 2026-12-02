# The join between sample.py, template.md and build.py

`../cuqml-beside-cudaq.md` is generated: its prose is `template.md`, and every number,
message and code sample on it is what one run of `sample.py` printed. This file fixes what
the three have to agree on.

## Files, all in this one folder

- `sample.py` — run once, on a GPU, with cuqml imported from this checkout and nothing
  uncommitted in it under `cuqml/`, `verify/`, `benchmarks/` or `README.md`:
  `python3 sample.py`. Writes `run.json` beside itself.
- `template.md` — prose, placeholders, citations. No number, message or code of its own.
- `build.py` — `python3 build.py`, no argument. Standard library only, no GPU. Reads
  `template.md`, `run.json`, `sample.py`; writes `../cuqml-beside-cudaq.md` whole or not at
  all.
- Each finds the others by its own location (`pathlib.Path(__file__).parent`).

## run.json

```
{
  "schema": 1,
  "complete": true,                      # the run reached its last line
  "stamp": {"commit": "<40 hex>", "dirty": ["<path>", ...], "script_sha256": "<64 hex>",
            "cuqml": "...", "cudaq": "...", "torch": "...", "gpu": "..."},
  "cells": [
    {"name": "surface",                  # what a {{cell:}}, {{code:}} or {{table:}} names
     "table": false,                     # true: stdout IS a Markdown table
     "source": "<the cell's lines of sample.py, as run>",
     "stdout": "<what those lines printed>",
     "seconds": 1.2,
     "records": [
       {"id": "chk-surface-names",       # see Ids
        "kind": "check",                 # check | refusal | probe | child | tripwire
        "ok": true,                      # probes are always ok
        "what": "<one line, as printed>",
        "difference": 1.2e-07, "bar": 1e-05, "bar_source": "verify/equivalence.py TOL",
        "reference": "qpp-cpu",          # what a check is against: every check names one
        "exception": "TypeError",        # a builtin by its name; any other as
                                         # "module.Name (FirstBuiltinBase)"
        "message": "<full text>", "names_cuqml": true}
     ]}
  ]
}
```

Keys that do not apply to a record are absent. A record that is not `ok` does not stop the
run: the script goes on to its last line, so one run shows every failure, and exits non-zero.
An exception nothing expected ends that cell with one failed record `{"id": "cell-<name>",
"kind": "tripwire", "ok": false, "exception", "message"}` and the run goes on with the next
cell. A `tripwire` under a `chk-` id is a fact of the run that CUDA-Q has no say in -- the
page's own entries, torch's behaviour, cuqml against itself.

## Ids

`^(chk|ref|prb|not|call)-[a-z0-9-]+(@(cuqml|tn)-(fp32|fp64))?$`. `chk-`, `ref-`, `prb-` are
records in `run.json`. `not-` and `call-` are declared in the template. The suffix is the
configuration a map, tour or program row ran on.

## Placeholders in template.md

| placeholder | renders as |
|---|---|
| `{{cell:NAME}}` | an anchor `<a id="cell-NAME"></a>`, the cell's source in a fenced `python` block, then its stdout in a fenced `text` block |
| `{{code:NAME}}` | the anchor and the source only |
| `{{table:NAME}}` | the anchor (unless `{{code:NAME}}` already gave it) and the cell's stdout as it is — a Markdown table — but for each id that is a code span of its own, which becomes its `{{ref:}}` link |
| `{{id:not-x}}`, `{{id:call-x}}` | declares the id here: an anchor `<a id="not-x"></a>` and the id as a code span |
| `{{ref:ID}}` | a link whose text is the id as a code span: to `#cell-NAME` of the cell holding that record, or to the anchor a `{{id:}}` declared |
| `{{cite:FILE › HEADING}}` | `FILE` as a code span, `›`, the heading in italics. `HEADING` may stop at a dash of the real heading |
| `{{cite:FILE::NAME}}` | `FILE::NAME` as a code span; `NAME` is a top-level `def` of `FILE` |
| `{{cite:FILE}}` | `FILE` as a code span |
| `{{index:messages}}` | one line per record that raised — every `ref-*`, and any other that holds an exception: its type, the message's first words and its last, `{{ref:}}` link |
| `{{probes:quiet}}` | within a line: the `{{ref:}}` link of each `prb-*` record that raised nothing, in run order |

`FILE` is relative to the repository's root (`README.md`, `benchmarks/README.md`,
`verify/x.py`, `CLAUDE.md`). Citations are plain text, not links, so the page reads the same
wherever it is copied. build.py resolves each at `stamp.commit` with
`git show <commit>:<FILE>`, in the repository it is in.

Every bullet and every table body row of the template carries a `{{ref:}}`, a `{{cite:}}`
or `{{probes:quiet}}`; the id a row declares is not evidence for it. The template holds no
fenced block, no line indented into a block of code, and no digit outside a placeholder, a
name in a code span or a heading's own number.

An id that a cell printed and that is neither a record of `run.json` nor declared by the
template is an unfilled placeholder.

## What build.py refuses

Eight cases, and this file's own join not being met, each by name, saying what was asked
and what was missing, and writing nothing:
a cell failed its own check; a placeholder is unfilled, or a cell is placed nowhere;
`sample.py` is not the file that ran; the run's commit is unknown, or tracked files differed
from it; a citation does not resolve; the template holds a fenced block or a numeral; a row
or bullet carries neither an id nor a citation; a budget is exceeded.

The budgets: the template against what 200 lines of 99 characters hold, counted in
characters, which a long line cannot hide; a cell's output at 20 lines; the run at 25
refusals and 12 probes. The page has no limit of its own. Its prose is the template's, and
the rest of it is what the run printed.
