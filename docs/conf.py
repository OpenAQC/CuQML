# Sphinx configuration for CuQML's documentation site, which .github/workflows/docs.yml builds
# and publishes. The pages are this folder's Markdown, rendered by MyST as written: index.md
# includes ../README.md and benchmarks.md includes ../benchmarks/README.md, so each text keeps
# one source.

import posixpath
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from docutils import nodes
from docutils.transforms import Transform
from sphinx.errors import ExtensionError

ROOT = Path(__file__).resolve().parent.parent
GITHUB = "https://github.com/OpenAQC/CuQML/blob/main/"

project = "CuQML"
# Read, not imported: `import cuqml` builds the CUDA-Q targets, which needs CUDA-Q.
with open(ROOT / "pyproject.toml", "rb") as pyproject:
    version = release = tomllib.load(pyproject)["project"]["version"]

extensions = ["myst_parser", "sphinxcontrib.mermaid"]
exclude_patterns = ["_build", "src"]  # src/ generates cuqml-beside-cudaq.md
myst_heading_anchors = 6  # GitHub's anchors, so api.md#import-order lands on its heading
myst_fence_as_directive = ["mermaid"]  # a diagram, as GitHub draws it
mermaid_height = "90vh"  # the default 500px box shrinks a tall diagram's text below reading

html_theme = "sphinx_rtd_theme"
html_baseurl = "https://openaqc.github.io/CuQML/"
html_show_copyright = False  # the repository names no copyright holder

# The theme keeps each table cell on one line, which stretches the docs' prose tables over
# thousands of pixels; they wrap, as on GitHub. The rule is written out at build time, so no
# _static folder holds it.
TABLE_CSS = ".wy-table-responsive table td, .wy-table-responsive table th {white-space: normal}"

# An inline link [text](target) outside code, to a file of this repository, leads to the site's
# page for that file, or to the file on GitHub where the site has no page for it: ../CLAUDE.md,
# ../verify/x.py. The README links to docs/ by GitHub address, as PyPI needs, and on the site
# those links stay on the site. Other link forms -- reference definitions, titled links, links
# in indented code -- are not rewritten, and a link one of them makes to a repository file
# fails the build at its end (_check_links), rather than shipping a broken or off-site link.
INCLUDED = {"README.md": "index.md", "benchmarks/README.md": "benchmarks.md"}  # file: its page
CODE = re.compile(
    r"^[ \t]*(?P<fence>(?P<c>[`~])(?P=c){2,}).*?(?:^[ \t]*(?P=fence)(?P=c)*[ \t]*$|\Z)"
    r"|(?<!`)(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=ticks)(?!`)",
    re.M | re.S,
)
LINK = re.compile(r"(?<!!)\[[^\[\]]*\]\((?P<target>[^()\s]+)\)")


def _site_link(target, folder):
    """The site's link for `target`, written in a file in `folder`; None to leave it as written."""
    path, hash_, anchor = target.partition("#")
    if path.startswith(GITHUB):
        path = path.removeprefix(GITHUB)
    elif path and not urlsplit(path).scheme:
        path = posixpath.normpath(posixpath.join(folder, path))
        if path.startswith("..") or not (ROOT / path).exists():
            return None  # outside the repository, or missing: MyST reports it
    else:
        return None  # an anchor on the same page, or another site
    parent, name = posixpath.split(path)
    page = INCLUDED.get(path) or (name if parent == "docs" and name.endswith(".md") else None)
    return (page or GITHUB + path) + hash_ + anchor


def _rewrite(text, folder):
    masked = CODE.sub(lambda m: "\0" * len(m[0]), text)  # a link in code is not a link
    parts, end = [], 0
    for m in LINK.finditer(masked):
        link = _site_link(m["target"], folder)
        if link is not None:
            parts += [text[end : m.start("target")], link]
            end = m.end("target")
    return "".join(parts) + text[end:]


def _page_read(app, docname, source):
    source[0] = _rewrite(source[0], posixpath.dirname(f"docs/{docname}"))


def _include_read(app, relative_path, parent_docname, content):
    included = (Path(app.srcdir) / relative_path).resolve().relative_to(ROOT)
    content[0] = _rewrite(content[0], included.parent.as_posix())


class RawHtmlAnchors(Transform):
    """Let [text](#x) reach an <a id="x"> written as raw HTML, as it does on GitHub."""

    default_priority = 878  # before MyST resolves anchors (879)

    def apply(self):
        for node in self.document.findall(nodes.raw):
            if "html" in node.get("format", "").split():
                for anchor in re.findall(r'\bid="([^"]+)"', node.astext()):
                    self.document.ids.setdefault(anchor, node)


def _write_css(app):
    if app.builder.format == "html":  # before the pages, which then carry its checksum
        static = Path(app.outdir) / "_static"
        static.mkdir(parents=True, exist_ok=True)
        (static / "cuqml.css").write_text(TABLE_CSS)


def _check_links(app, exception):
    """Fail the build where a link to a repository file got past the rewrite above: copied into
    _downloads, or left on GitHub though the site has that page."""
    if exception is not None or app.builder.format != "html":
        return
    out = Path(app.outdir)
    missed = [p.relative_to(out).as_posix() for p in (out / "_downloads").rglob("*") if p.is_file()]
    on_github = re.compile(r'href="' + re.escape(GITHUB)
                           + r'(README\.md|benchmarks/README\.md|docs/[^/"#]+\.md)')
    for page in out.rglob("*.html"):
        missed += [f"{page.relative_to(out)}: {m[1]}" for m in on_github.finditer(page.read_text())]
    if missed:
        raise ExtensionError("links to repository files the rewrite in conf.py did not reach: "
                             + "; ".join(missed[:10]))


def setup(app):
    app.connect("source-read", _page_read)
    app.connect("include-read", _include_read)
    app.add_transform(RawHtmlAnchors)
    app.add_css_file("cuqml.css")
    app.connect("builder-inited", _write_css)
    app.connect("build-finished", _check_links)
