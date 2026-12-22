"""Builds the site into _site/.

    python build.py            links work at the web root (local preview)
    python build.py /ds-portfolio   links work under that path (GitHub Pages)

pages/*.html      hand-written pages: "key: value" lines, a blank line, then the body
Laboratory_*.ipynb, Blog_*.md   rendered at the same addresses the old site used
"""
import html, json, pathlib, re, shutil, sys

import nbformat
from nbconvert import HTMLExporter
from nbconvert.filters.markdown import markdown2html
from pygments.formatters import HtmlFormatter

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "_site"
BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else ""
REPO = "https://github.com/kawlows/ds-portfolio/blob/main/"

LABS = [  # file stem, address, title, summary
    ("Laboratory_Task_2_Forward_Pass", "laboratory-task-2-forward-pass", "Forward pass by hand",
     "One pass through a tiny two-layer network, with every weighted sum and ReLU worked out step by step."),
    ("Laboratory_Task_3_Forward_Backward_Propagation", "laboratory-task-3-forward-backward-propagation",
     "Backpropagation in NumPy",
     "The same small network, now with the gradients and one weight update written without a deep learning library."),
    ("Laboratory_Task_4_Linear_Regression", "laboratory-task-4-linear-regression", "Predicting diabetes progression",
     "A small PyTorch network on scikit-learn's 442-patient diabetes dataset. On 89 test patients its average error is 49.6 points."),
    ("Laboratory_Task_5_Tensor_Operations", "laboratory-task-5-tensor-operations", "Tensor operations in PyTorch",
     "Creating, reshaping, slicing and multiplying tensors."),
    ("Laboratory_Task_6_CNN_Architecture", "laboratory-task-6-cnn-architecture", "Building a CNN from a diagram",
     "A four-layer convolutional network built from an architecture diagram. It reaches 96.3% test accuracy on MNIST after one epoch."),
    ("Laboratory_Task_7_Pretrained_Models", "laboratory-task-7-pretrained-models", "Five pretrained models on cats and dogs",
     "Five ImageNet models, used without any fine-tuning, on 1,000 photos. All of them miss cats more often than dogs."),
]
BLOG = ("Blog_Learning_Rate_CNN.md", "blog-learning-rate-cnn")

LAYOUT = (ROOT / "layout.html").read_text(encoding="utf8")
MATHJAX = ('<script>MathJax={tex:{inlineMath:[["$","$"],["\\\\(","\\\\)"]]}}</script>'
           '<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>')


def write(address, title, description, body, head=""):
    page = LAYOUT
    for key, value in {"title": html.escape(title), "description": html.escape(description, quote=True),
                       "head": head, "body": body,
                       "credit": '\n    <p class="credit">SONARA award photo from USTP. <a href="https://commons.wikimedia.org/wiki/File:Banaue_Philippines_Batad-Rice-Terraces-03.jpg">Rice terraces photo</a> by CEphoto, Uwe Aranas, <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a>.</p>' if "sonara-team" in body else ""}.items():
        page = page.replace("{{" + key + "}}", value)
    target = OUT / address / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page.replace("{{base}}", BASE), encoding="utf8")


def article(title, summary, body, source, after=""):
    return (f'<main class="wrap article"><header><h1>{html.escape(title)}</h1><p class="lead">{html.escape(summary)}</p>'
            f'<p><a href="{REPO}{source}">View the source on GitHub</a></p></header>'
            f'<div class="prose">{body}</div>{after}</main>')


def clean_notebook(body):
    """Drops the inline Times New Roman styling and turns the bold h4 lines into real headings."""
    body = re.sub(r'\s(?:style|class)="[^"]*(?:font-family|alert)[^"]*"', "", body)
    body = re.sub(r"<h[1-6][^>]*>\s*<strong>(.*?)</strong>.*?</h[1-6]>", r"<h2>\1</h2>", body, flags=re.S)
    return body.replace("<table", '<div class="scroll"><table').replace("</table>", "</table></div>")


def build_labs():
    exporter = HTMLExporter(template_name="basic", exclude_input_prompt=True, exclude_output_prompt=True)
    for i, (stem, address, title, summary) in enumerate(LABS):
        body, _ = exporter.from_notebook_node(nbformat.read(ROOT / f"{stem}.ipynb", as_version=4))
        near = [(n, LABS[n]) for n in (i - 1, i + 1) if 0 <= n < len(LABS)]
        nav = "".join(f'<a href="{{{{base}}}}/{lab[1]}/">{"Previous" if n < i else "Next"}: {lab[2]}</a>' for n, lab in near)
        write(address, title, summary,
              article(title, summary, clean_notebook(body), f"{stem}.ipynb", f'<nav class="nextprev" aria-label="Labs">{nav}</nav>'),
              MATHJAX if re.search(r"\$[^$\n]+\$", body) else "")


def build_blog():
    name, address = BLOG
    front, text = (ROOT / name).read_text(encoding="utf8").split("---\n", 2)[1:]
    meta = dict(line.split(": ", 1) for line in front.strip().splitlines())

    def figure(m):
        alt = re.search(r":alt: (.*)", m[2])[1]
        caption = markdown2html(re.sub(r"^:\w+:.*\n", "", m[2], flags=re.M).strip())
        return f'\n<figure><img src="{{{{base}}}}/{m[1]}" alt="{html.escape(alt, quote=True)}" loading="lazy"><figcaption>{caption}</figcaption></figure>\n'

    body = markdown2html(re.sub(r":::\{figure\} (\S+)\n(.*?)\n:::", figure, text, flags=re.S))
    body = body.replace("<table", '<div class="scroll"><table').replace("</table>", "</table></div>")
    assert ":::" not in body, "unhandled directive in the blog post"
    write(address, meta["title"], meta["subtitle"], article(meta["title"], meta["subtitle"] + ".", body, name), MATHJAX)


def build_pages():
    beer = [l.rsplit(",", 1) for l in (ROOT / "data/ausbeer.csv").read_text().splitlines()[1:] if l]
    charts = {
        "milk": json.loads((ROOT / "data/milk_forecast.json").read_text()),
        # intercept and slope from section 4.1 of the Group 3 notebook
        "beer": {"x": [q for q, _ in beer], "actual": [float(v) for _, v in beer],
                 "line": [round(338.118 + 0.7120 * t, 1) for t in range(len(beer))]},
    }
    for path in (ROOT / "pages").glob("*.html"):
        front, body = path.read_text(encoding="utf8").split("\n\n", 1)
        meta = dict(line.split(": ", 1) for line in front.splitlines())
        body = re.sub(r"\{\{data:(\w+)\}\}", lambda m: json.dumps(charts[m[1]]), body)
        write("" if path.stem == "index" else path.stem, meta["title"], meta["description"], body)


def check():
    """Every internal link and image must exist in the build."""
    for page in OUT.rglob("*.html"):
        text = page.read_text(encoding="utf8")
        assert "{{" not in re.sub(r"<(pre|script)\b.*?</\1>", "", text, flags=re.S), f"unfilled placeholder in {page}"
        for url in re.findall(r'(?:href|src)="([^"]+)"', text):
            if url.startswith(("http", "mailto:", "data:", "#")):
                continue
            if url.startswith("../"):  # the Tekken page also runs on its own, so it links relatively
                assert (page.parent / url / "index.html").is_file(), f"{page}: missing {url}"
                continue
            assert url.startswith(BASE + "/"), f"{page}: {url}"
            path, _, anchor = url[len(BASE):].partition("#")
            target = OUT / path.lstrip("/")
            target = target / "index.html" if path.endswith("/") else target
            assert target.is_file(), f"{page}: missing {url}"
            assert not anchor or f'id="{anchor}"' in target.read_text(encoding="utf8"), f"{page}: missing #{anchor}"


if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "static", OUT / "static")
    shutil.copytree(ROOT / "images", OUT / "images")
    shutil.copytree(ROOT / "tekken", OUT / "tekken", ignore=shutil.ignore_patterns("*.py", "*.md", "*.parquet", "__pycache__"))
    (OUT / "static/code.css").write_text(HtmlFormatter(style="friendly").get_style_defs(".highlight"))
    (OUT / ".nojekyll").touch()
    build_labs(); build_blog(); build_pages(); check()
    print("built", len(list(OUT.rglob("*.html"))), "pages")
