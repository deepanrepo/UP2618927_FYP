"""Render the report snippets N1 to N12 from the executed full-pipeline notebook
as JupyterLab-style PNGs: the code cell with its real execution count, then
its real output. Nothing is retyped; the code and the output are read from
notebooks/00_full_pipeline.ipynb (cells tagged report-N1 ... report-N12 by
tools/build_full_notebook.py), so run the notebook first:

    python tools/build_full_notebook.py
    cd notebooks && python -m jupyter nbconvert --to notebook --execute --inplace 00_full_pipeline.ipynb
    cd .. && python tools/render_notebook_snippets.py

Print size: 15 cm wide. The page is laid out 567 CSS px wide (15 cm at 96 px
per inch, so 1 px = 0.75 pt in print) and captured at 3.125x, which gives
1772 px, saved with 300 dpi metadata. Every text is at least 12.2 px (9.15 pt).
The script fails if any line would wrap or overflow, if any text is smaller,
or if a path, user name or traceback appears in a snippet.

Output: results/figures_final/snippets/N1.png ... N12.png
"""

import html
import json
import re
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "00_full_pipeline.ipynb"
OUT_DIR = ROOT / "results" / "figures_final" / "snippets"
SNIPPETS = [f"N{i}" for i in range(1, 13)]

PAGE_PX = 567            # 15 cm at 96 CSS px per inch
SCALE = 3.125            # 567 x 3.125 = 1772 px = 15 cm at 300 dpi
DPI = 300
FONT_PX = 12.2           # 9.15 pt at print size
MIN_PX = 12.0            # 9 pt

# Anything that could identify a machine or a person, or that is noise.
FORBIDDEN = [r"[A-Za-z]:\\", r"/home/", r"/Users/", r"\\Users\\", r"Traceback", r"Warning",
             r"\d+%\|", r"it/s", r"elapsed"]

CSS = """
html, body { margin: 0; padding: 0; background: #ffffff; }
#snip { width: %(page)dpx; box-sizing: border-box; border: 1px solid #c8c8c8; background: #ffffff;
        padding: 6px 6px 4px 6px; font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;
        font-size: %(font)spx; line-height: 1.32; color: #212121; }
.row { display: flex; align-items: flex-start; margin-bottom: 4px; }
.prompt { flex: 0 0 56px; text-align: right; padding: 5px 6px 0 0; box-sizing: border-box;
          white-space: nowrap; overflow: visible; }
.prompt.in { color: #307fc1; } .prompt.out { color: #bf5b3d; }
.body { flex: 1 1 auto; min-width: 0; }
.input { background: #f5f5f5; border: 1px solid #e0e0e0; border-radius: 2px; padding: 4px 5px; }
pre { margin: 0; font-family: inherit; font-size: inherit; line-height: inherit; white-space: pre;
      overflow: hidden; }
.stream { padding: 5px 0 1px 1px; }
.html { padding: 4px 0 2px 1px; overflow: hidden; }
table.dataframe { border-collapse: collapse; border: none; font-family: Arial, 'Liberation Sans', sans-serif;
                  font-size: %(font)spx; color: #212121; }
table.dataframe th, table.dataframe td { padding: 2px 5px; text-align: right; vertical-align: middle;
                  border: none; white-space: normal; }  /* wraps at spaces only when the table needs it */
table.dataframe th { font-weight: bold; }
table.dataframe tbody th { white-space: normal; max-width: 170px; }  /* long row labels wrap, not shrink */
table.dataframe thead { border-bottom: 1px solid #212121; vertical-align: bottom; }
table.dataframe tbody tr:nth-child(odd) { background: #f5f5f5; }
%(pygments)s
"""


def text_of(output):
    if output["output_type"] == "stream":
        return "".join(output["text"])
    data = output.get("data", {})
    return "".join(data.get("text/plain", ""))


def strip_style(fragment):
    # pandas puts a scoped <style> block in front of each table; the page CSS replaces it.
    return re.sub(r"<style scoped>.*?</style>", "", fragment, flags=re.S)


def cell_html(cell):
    count = cell["execution_count"]
    code = highlight(cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"]),
                     PythonLexer(), HtmlFormatter(nowrap=True, style="default"))
    parts = [f'<div class="row"><div class="prompt in">In&nbsp;[{count}]:</div>'
             f'<div class="body"><div class="input"><pre class="highlight">{code}</pre></div></div></div>']
    for output in cell["outputs"]:
        kind = output["output_type"]
        prompt = f'Out[{count}]:' if kind == "execute_result" else ""
        cls = "out" if prompt else ""
        if kind == "stream":
            content = f'<pre class="stream">{html.escape("".join(output["text"]).rstrip())}</pre>'
        elif "text/html" in output.get("data", {}):
            content = f'<div class="html">{strip_style("".join(output["data"]["text/html"]))}</div>'
        else:
            content = f'<pre class="stream">{html.escape(text_of(output).rstrip())}</pre>'
        parts.append(f'<div class="row"><div class="prompt {cls}">{prompt}</div>'
                     f'<div class="body">{content}</div></div>')
    return "\n".join(parts)


CHECK_JS = """() => {
    const snip = document.getElementById('snip');
    const bad = [];
    for (const el of snip.querySelectorAll('pre, .html, .input, table')) {
        if (el.scrollWidth > el.clientWidth + 0.5 && el.tagName !== 'TABLE') bad.push('overflow ' + el.className);
    }
    const tables = [...snip.querySelectorAll('table')];
    for (const t of tables) {
        if (t.getBoundingClientRect().right > snip.getBoundingClientRect().right - 6) bad.push('table too wide');
    }
    let minPx = 1e9;
    const walker = document.createTreeWalker(snip, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
        const n = walker.currentNode;
        if (!n.textContent.trim()) continue;
        minPx = Math.min(minPx, parseFloat(getComputedStyle(n.parentElement).fontSize));
    }
    return {bad, minPx, width: snip.getBoundingClientRect().width, height: snip.getBoundingClientRect().height};
}"""


def main():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    tagged = {}
    for cell in nb["cells"]:
        for tag in cell.get("metadata", {}).get("tags", []):
            if tag.startswith("report-"):
                tagged[tag[len("report-"):]] = cell
    missing = [s for s in SNIPPETS if s not in tagged]
    assert not missing, f"no tagged cell for {missing}; rebuild and execute the notebook"

    css = CSS % {"page": PAGE_PX, "font": FONT_PX,
                 "pygments": HtmlFormatter(style="default").get_style_defs(".highlight")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": PAGE_PX + 40, "height": 1200}, device_scale_factor=SCALE)
        for name in SNIPPETS:
            cell = tagged[name]
            assert cell["execution_count"] is not None, f"{name} was not executed"
            assert not any(o["output_type"] == "error" for o in cell["outputs"]), f"{name} raised an error"
            source = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
            shown = source + "\n" + "\n".join(text_of(o) for o in cell["outputs"])
            for pattern in FORBIDDEN:
                assert not re.search(pattern, shown), f"{name}: forbidden text {pattern!r}"
            assert len(source.splitlines()) <= 6, f"{name}: more than 6 code lines"

            page.set_content(f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head>"
                             f"<body><div id='snip'>{cell_html(cell)}</div></body></html>")
            page.evaluate("document.fonts.ready")
            # Table cells may wrap at spaces only; a cell without one (a number, a CVE id) stays on one line.
            page.evaluate(r"""() => document.querySelectorAll('table.dataframe th, table.dataframe td').forEach(c => {
                if (!/\s/.test(c.textContent.trim())) c.style.whiteSpace = 'nowrap'; })""")
            check = page.evaluate(CHECK_JS)
            assert not check["bad"], f"{name}: {check['bad']}"
            assert check["minPx"] >= MIN_PX, f"{name}: text at {check['minPx']} px"
            path = OUT_DIR / f"{name}.png"
            page.locator("#snip").screenshot(path=str(path))
            img = Image.open(path).convert("RGB")
            img.save(path, dpi=(DPI, DPI))
            w, h = img.size
            width_cm = w / DPI * 2.54
            # A CSS px is 0.75 pt when the page prints at 567 px = 15 cm; scale for the actual width.
            smallest_pt = check["minPx"] * 0.75 * (15.0 / width_cm) * (w / (PAGE_PX * SCALE))
            print(f"{name}: In [{cell['execution_count']}]  {w}x{h} px = {width_cm:.2f} x "
                  f"{h / DPI * 2.54:.2f} cm at {DPI} dpi, smallest text {smallest_pt:.2f} pt at 15 cm")
        browser.close()


if __name__ == "__main__":
    sys.exit(main())
