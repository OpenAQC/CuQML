"""Render template.md and run.json into cuqml-beside-cudaq.md, whole or not at all.

    python3 build.py

Everything is read from beside this file: template.md (prose, placeholders, citations),
run.json (what the one run of sample.py printed and checked) and sample.py (for its hash).
The page is written one folder up. The repository is the one this file is in, read at the
commit the run stamped, through `git show`, so a later working tree cannot change a
citation. CONTRACT.md fixes the placeholders, run.json's shape and the ids.

Every problem found is printed, and if there is one nothing is written.
"""
import ast
import collections
import functools
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
PAGE = HERE.parent / "cuqml-beside-cudaq.md"

# What a problem is filed under: the eight refusals CONTRACT.md names, then the join.
FAILED = "a cell failed its own check"
UNFILLED = "a placeholder is unfilled, or a cell is placed nowhere"
NOT_THE_RUN = "sample.py is not the file that ran"
COMMIT = "the run's commit is unknown, or tracked files differed from it"
CITATION = "a citation does not resolve"
TYPED = "the template holds a fenced block or a numeral"
BARE = "a row or bullet carries neither an id nor a citation"
BUDGET = "a budget is exceeded"
JOIN = "CONTRACT.md's join is not met"

# The budgets. The template's is a length, counted in characters, which a long line cannot
# hide: what its lines hold at the project's width. A cell's output is counted in lines. The
# page is those two together and has no limit of its own: what it holds past its prose is
# what a run printed.
CELL_LINES, REFUSALS, PROBES, TEMPLATE_LINES, WIDTH = 20, 25, 12, 200, 99
LEADING, LAST = 14, 10  # words of a message in the index: its label and claim, then its remedy

ID = r"(?:%s)-[a-z0-9-]+(?:@(?:cuqml|tn)-(?:fp32|fp64))?"
RECORD_ID = re.compile(ID % "chk|ref|prb")
DECLARED_ID = re.compile(ID % "not|call")
CELL_NAME = re.compile(r"[a-z0-9-]+")  # it becomes an anchor
# On a page an id stands alone: a piece of a longer name or of a string under construction
# is not one.
ID_ON_A_PAGE = re.compile(r"(?<![\w-])" + ID % "chk|ref|prb|not|call" + r"(?<!-)(?![\w@{-])")
PLACEHOLDER = re.compile(r"\{\{(\w+):(.*?)\}\}")
CELL_KINDS = ("cell", "code", "table")
BLOCKS = CELL_KINDS + ("index",)
CARRIES = re.compile(r"\{\{(ref|cite|probes):")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
ID_SPAN = re.compile("`(" + ID % "chk|ref|prb|not|call" + ")`")
NUMERAL = re.compile(r"\d+(?:[.,]\d+)*")
TYPED_NUMERAL = re.compile(r"(?<![\w.])\d[\w.]*")  # in a code span, and no part of a name
INDENTED = re.compile(r"(?: {4}|\t)\s*\S")
HEADING_NUMBER = re.compile(r"^#+\s*§?\d+(?:\.\d+)*")
FENCE = re.compile(r" {0,3}(```|~~~)")
BULLET = re.compile(r"\s*[-*+]\s")
TABLE_RULE = re.compile(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?")


def stop(problems):
    """Print every problem and end, having written nothing."""
    noun = "problem" if len(problems) == 1 else "problems"
    print(f"build.py: {PAGE.name} was not written, {len(problems)} {noun}:", file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    sys.exit(1)


def git(checkout, *args):
    """A read-only git command in the checkout: what it printed, or else why it failed."""
    try:
        done = subprocess.run(["git", "-C", checkout, *args], capture_output=True,
                              encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None, "git is not installed"
    if done.returncode == 0:
        return done.stdout, None
    return None, (done.stderr.strip().splitlines() or [f"git exited {done.returncode}"])[0]


def shape(run):
    """What run.json lacks of CONTRACT.md's shape. Nothing else is read of it until nothing."""
    def lacks(holder, what, keys):
        return [f"{JOIN}: run.json's {what} holds no {key!r}" for key in keys if key not in holder]

    if not isinstance(run, dict) or run.get("schema") != 1:
        return [f"{JOIN}: run.json was asked for at schema 1, and does not say it is that"]
    found = lacks(run, "top level", ("complete", "stamp", "cells"))
    if found:
        return found
    found = lacks(run["stamp"], "stamp", ("commit", "dirty", "script_sha256"))
    for cell in run["cells"]:
        what = f"cell {cell.get('name')!r}"
        found += lacks(cell, what, ("name", "table", "source", "stdout", "records"))
        for record in cell.get("records", ()):
            found += lacks(record, f"record {record.get('id')!r} of {what}", ("id", "ok"))
    return found


def items(lines):
    """Each bullet and each table body row of the template, as [its line number, its text]."""
    found, in_bullet = [], False
    for number, line in enumerate(lines, 1):
        after = lines[number] if number < len(lines) else ""
        if BULLET.match(line):
            found.append([number, line])
            in_bullet = True
        elif line.lstrip().startswith("|"):
            in_bullet = False
            if not (TABLE_RULE.fullmatch(line.strip()) or TABLE_RULE.fullmatch(after.strip())):
                found.append([number, line])
        elif in_bullet and line.strip() and not line.startswith("#"):
            found[-1][1] += " " + line  # a bullet's text runs on to the next blank line
        else:
            in_bullet = False
    return found


def template_problems(lines):
    """What the template may not hold: cases 6 and 7, and its own budget."""
    problems, fenced, characters = [], False, sum(map(len, lines))
    if len(lines) > TEMPLATE_LINES or characters > TEMPLATE_LINES * WIDTH:
        problems.append(f"{BUDGET}: template.md may hold {TEMPLATE_LINES} lines of {WIDTH} "
                        f"characters, {TEMPLATE_LINES * WIDTH} characters in all, and holds "
                        f"{characters} characters in {len(lines)} lines")
    for number, line in enumerate(lines, 1):
        if FENCE.match(line):
            fenced = not fenced
            if fenced:
                problems.append(f"{TYPED}: template.md line {number} opens a fenced block, "
                                "and code reaches the page only from the run")
        elif (INDENTED.match(line) and not fenced
              and not "".join(lines[number - 2:number - 1]).strip()):
            problems.append(f"{TYPED}: template.md line {number} is indented after a blank "
                            "line, which makes it a block of code, and code reaches the page "
                            "only from the run")
        plain = PLACEHOLDER.sub("", line)
        numeral = NUMERAL.search(HEADING_NUMBER.sub("", CODE_SPAN.sub("", plain)))
        if numeral:
            problems.append(f"{TYPED}: template.md line {number} holds {numeral.group()!r} "
                            "outside a code span, a placeholder or a heading's number, and "
                            "numbers reach the page only from the run")
        for code in CODE_SPAN.finditer(plain):
            numeral = TYPED_NUMERAL.search(code.group(2))
            if numeral:
                problems.append(f"{TYPED}: template.md line {number} holds {numeral.group()!r} "
                                f"in the code span {code.group()}, where it is no part of a "
                                "name, and numbers reach the page only from the run")
    for number, text in items(lines):
        if not CARRIES.search(text):
            problems.append(f"{BARE}: the bullet or table row at template.md line {number} "
                            "holds no {{ref:}}, {{cite:}} or {{probes:}}, and an id it declares "
                            "is no evidence for it")
    return problems


def headings(markdown):
    """The text of each heading outside a fenced block, without its code-span marks."""
    found, fenced = [], False
    for line in markdown.splitlines():
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced and line.startswith("#"):
            found.append(line.lstrip("#").strip().replace("`", ""))
    return found


def unresolved(citation, show):
    """What a citation asks of the repository at the run's commit and does not find there."""
    file, arrow, heading = (part.strip() for part in citation.partition("›"))
    file, colons, name = file.partition("::")
    text = show(file) if file else None
    if text is None:
        return f"no such file as {file!r}"
    if arrow:
        cited = heading.replace("`", "")
        if not cited or not any(real == cited or real.startswith(cited)
                                and real[len(cited):].lstrip()[:1] in ("—", "–")
                                for real in headings(text)):
            return f"{file} has no heading {heading!r}, whole or up to a dash"
    if colons:
        try:
            body = ast.parse(text).body
        except SyntaxError as error:
            return f"{file} does not parse as Python ({error})"
        if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in body):
            return f"{file} has no top-level def {name!r}"
    return None


def ticks(text, least):
    """A run of backticks longer than any in the text, and at least `least` long."""
    return "`" * max(least, 1 + max(map(len, re.findall("`+", text)), default=0))


def block(language, text):
    """The text as a fenced block."""
    fence = ticks(text, 3)
    return "\n".join((fence + language, text.strip("\n"), fence))


def span(text):
    """The text as a code span."""
    pad = " " if "`" in text[:1] + text[-1:] else ""
    return ticks(text, 1) + pad + text + pad + ticks(text, 1)


def ids_on(page):
    """The ids a page holds."""
    return {match.group() for line in page.splitlines()
            for match in ID_ON_A_PAGE.finditer(line)}


def main():
    absent = [name for name in ("template.md", "run.json", "sample.py")
              if not (HERE / name).is_file()]
    if absent:
        stop([f"{JOIN}: {name} is read from beside build.py, and is not in {HERE}"
              for name in absent])
    old = PAGE.read_text(encoding="utf-8") if PAGE.is_file() else None
    template = (HERE / "template.md").read_text(encoding="utf-8")
    lines = template.splitlines()
    try:
        run = json.loads((HERE / "run.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        stop([f"{FAILED}: run.json is incomplete: it does not read as JSON ({error})"])
    problems = shape(run)
    if problems:
        stop(problems)

    stamp, records = run["stamp"], [(cell, record) for cell in run["cells"]
                                    for record in cell["records"]]
    cells = {cell["name"]: cell for cell in run["cells"]}
    holder = {record["id"]: cell["name"] for cell, record in records}
    # What the index holds: every record that raised. A refusal that held is one of them, so
    # it has to say what was raised; one that did not hold is already a failed check.
    raised = [record for _, record in records if "exception" in record or "message" in record
              or record["id"].startswith("ref-") and record["ok"] is True]
    quiet = [record["id"] for _, record in records if record["id"].startswith("prb-")
             and "exception" not in record]
    asked = [(match.group(1), match.group(2).strip()) for match in PLACEHOLDER.finditer(template)]
    declared = [name for kind, name in asked if kind == "id"]
    known = {*holder, *declared}
    problems = template_problems(lines)

    # The join: every name once, every id in the grammar.
    for what, given in (("cell", [cell["name"] for cell in run["cells"]]),
                        ("record id", [record["id"] for _, record in records]),
                        ("declared id", declared)):
        problems += [f"{JOIN}: the {what} {name!r} is given twice, and is one thing"
                     for name in sorted(set(given)) if given.count(name) > 1]
    problems += [f"{JOIN}: {{{{id:{name}}}}} declares an id outside the grammar "
                 f"{DECLARED_ID.pattern}" for name in declared if not DECLARED_ID.fullmatch(name)]
    problems += [f"{JOIN}: the cell name {name!r} is outside the grammar {CELL_NAME.pattern}"
                 for name in cells if not CELL_NAME.fullmatch(name)]

    # 1: any cell failed its own check.
    if run["complete"] is not True:
        problems.append(f"{FAILED}: run.json is incomplete: the run did not reach its last line")
    for cell, record in records:
        if record["ok"] is not True:
            rest = ", ".join(f"{key}={value!r}" for key, value in record.items()
                             if key not in ("id", "ok"))
            problems.append(f"{FAILED}: record {record['id']!r} of cell {cell['name']!r} "
                            f"is not ok ({rest})")
        elif not RECORD_ID.fullmatch(record["id"]):
            problems.append(f"{JOIN}: the record id {record['id']!r} of cell "
                            f"{cell['name']!r} is outside the grammar {RECORD_ID.pattern}")

    # 3: sample.py beside this file is not the file that ran.
    beside = hashlib.sha256((HERE / "sample.py").read_bytes()).hexdigest()
    if beside != stamp["script_sha256"]:
        problems.append(f"{NOT_THE_RUN}: the run stamped a script of SHA-256 "
                        f"{stamp['script_sha256']}, and sample.py's is {beside}")

    # 4: the run's commit is unknown, or tracked files differed from it.
    commit = str(stamp["commit"])
    checkout = str(HERE)
    if re.fullmatch("[0-9a-f]{40}", commit):
        lost = git(checkout, "cat-file", "-e", commit + "^{commit}")[1]
    else:
        lost = "a commit is named by its 40 hex digits"
    found = lost is None
    if not found:
        problems.append(f"{COMMIT}: the run stamped {commit!r}, and that commit could not be "
                        f"read in the repository this file is in ({lost}); no citation was "
                        "looked up")
    if stamp["dirty"]:
        problems.append(f"{COMMIT}: the run stamped {commit!r} and these tracked files "
                        f"differed from it: {', '.join(stamp['dirty'])}")

    @functools.cache
    def show(file):
        """A file of the checkout as the run's commit holds it, or None."""
        return git(checkout, "show", f"{commit}:{file}")[0]

    def link(name):
        return f"[`{name}`](#{'cell-' + holder[name] if name in holder else name})"

    def index_line(record):
        """What a record raised: its type, its message's leading words and its last, which
        tell two refusals with one label apart, and a link to its cell."""
        words = record["message"].split()
        if len(words) > LEADING + LAST:
            text = f"{span(' '.join(words[:LEADING]))} … {span(' '.join(words[-LAST:]))}"
        else:
            text = span(" ".join(words))
        return f"- `{record['exception']}` · {text} · {link(record['id'])}"

    def linked(printed):
        """A table the run printed, each id that is a code span of its own made a link."""
        return ID_SPAN.sub(lambda match: link(match.group(1)) if match.group(1) in known
                           else match.group(), printed)

    anchored = set()

    def fill(number, line, match):
        """What one placeholder renders as. An unfilled one is a problem, and renders as ''."""
        whole, kind, name = match.group(), match.group(1), match.group(2).strip()

        def unfilled(why):
            problems.append(f"{UNFILLED}: template.md line {number}: {whole} {why}")
            return ""

        if kind in BLOCKS and line.strip() != whole:
            return unfilled("renders a block, and does not stand alone on its line")
        if kind in CELL_KINDS:
            cell = cells.get(name)
            if cell is None:
                return unfilled("names a cell, and run.json holds no cell of that name")
            if kind != "code" and not cell["stdout"].strip():
                return unfilled("asks for what the cell printed, and it printed nothing")
            if kind == "table" and cell["table"] is not True:
                return unfilled("asks for a table, and run.json does not mark what the cell "
                                "printed as a table")
            parts = [] if name in anchored else [f'<a id="cell-{name}"></a>']
            anchored.add(name)
            if kind != "table":
                parts.append(block("python", cell["source"]))
            if kind != "code":
                printed = cell["stdout"].strip("\n")
                parts.append(linked(printed) if kind == "table" else block("text", printed))
            return "\n\n".join(parts)
        if kind == "id":
            return f'<a id="{name}"></a>`{name}`'
        if kind == "ref":
            if name not in known:
                return unfilled("names an id that run.json does not hold and no {{id:}} declares")
            return link(name)
        if kind == "cite":
            why = unresolved(name, show) if found else None
            if why:
                problems.append(f"{CITATION}: template.md line {number}: {whole}: {why}, at "
                                f"{commit}")
            file, _, heading = (part.strip() for part in name.partition("›"))
            return f"`{file}` › *{heading}*" if heading else f"`{file}`"
        if whole == "{{index:messages}}":
            lacking = [record["id"] for record in raised
                       if not (record.get("exception") and record.get("message"))]
            if lacking:
                return unfilled("asks for the exception and the message of every ref-* record "
                                "and of every other record that raised, and run.json holds "
                                f"neither or one for {', '.join(lacking)}")
            by_message = sorted(raised, key=lambda record: record["message"])
            return "\n".join(map(index_line, by_message))
        if whole == "{{probes:quiet}}":
            if not quiet:
                return unfilled("asks for the prb-* records that raised nothing, and run.json "
                                "holds none")
            return ", ".join(map(link, quiet))
        return unfilled("is not a placeholder of CONTRACT.md")

    # 2 and 5, while rendering: every placeholder filled, every citation resolved.
    rendered = []
    for number, line in enumerate(lines, 1):
        if "{{" in PLACEHOLDER.sub("", line):
            problems.append(f"{UNFILLED}: template.md line {number} opens a placeholder that "
                            "is not {{kind:name}}")
        rendered.append(PLACEHOLDER.sub(functools.partial(fill, number, line), line))
    page = "\n".join(rendered) + "\n"
    placed = {name for kind, name in asked if kind in CELL_KINDS}
    problems += [f"{UNFILLED}: cell {name!r} of run.json is named by no {{{{cell:}}}}, "
                 "{{code:}} or {{table:}}" for name in cells if name not in placed]
    problems += [f"{UNFILLED}: cell {name!r} printed the id {printed!r}, and run.json holds "
                 "no record of that id and no {{id:}} declares it" for name, cell in cells.items()
                 for printed in sorted(ids_on(cell["stdout"]) - known)]

    # The ids the page being replaced held and this one lacks: reported, not refused.
    withdrawn = sorted(ids_on(old or "") - ids_on(page))

    # 8: a budget is exceeded.
    count = collections.Counter(name.split("-")[0] for name in [*holder, *declared])
    for prefix, most in (("ref", REFUSALS), ("prb", PROBES)):
        if count[prefix] > most:
            problems.append(f"{BUDGET}: the run may hold {most} {prefix}-* records, and holds "
                            f"{count[prefix]}")
    for name, cell in cells.items():
        printed = len(cell["stdout"].strip("\n").splitlines())
        if printed > CELL_LINES:
            problems.append(f"{BUDGET}: a cell may print {CELL_LINES} lines, and cell {name!r} "
                            f"printed {printed}")
    length = f"{len(page)} characters in {len(page.splitlines())} lines"

    if problems:
        stop(problems)
    scratch = PAGE.with_name(PAGE.name + ".tmp")
    scratch.write_text(page, encoding="utf-8")
    os.replace(scratch, PAGE)
    cites = sum(kind == "cite" for kind, _ in asked)
    print(f"{PAGE.name}: {length}, from the run at {commit}")
    print(f"{len(cells)} cells; {count['chk']} chk, {count['ref']} ref of at most {REFUSALS}, "
          f"{count['prb']} prb of at most {PROBES}; {count['not']} not, {count['call']} call; "
          f"{cites} citations")
    print("ids withdrawn: " + (", ".join(withdrawn) or "none")
          + ("" if old is not None else " (no page was here to replace)"))


if __name__ == "__main__":
    main()
