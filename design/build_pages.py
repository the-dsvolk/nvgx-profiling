#!/usr/bin/env python3
"""Build the interactive diagram pages for GitHub Pages from the committed .excalidraw files.

  python3 design/build_pages.py

For every design/img/<name>.excalidraw, writes design/img/<name>.html: a small page that embeds the
scene and loads the shared Excalidraw editor from design/editor/. Also writes design/index.html, a list
of the diagrams with their PNG previews. Run it after changing a diagram and commit the results;
GitHub Pages serves them from main at https://the-dsvolk.github.io/nvgx-profiling/design/
(the site root, index.html in the repo root, redirects there).
"""
import html
import json
from pathlib import Path

DESIGN = Path(__file__).resolve().parent
IMG = DESIGN / "img"
ASSETS = "https://unpkg.com/@excalidraw/excalidraw@0.18.0/dist/prod/"  # editor UI fonts

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<link rel="stylesheet" href="../editor/editor.css">
<style>html,body,#root{{margin:0;height:100%}}</style>
</head><body><div id="root"></div>
<script>window.EXCALIDRAW_ASSET_PATH = "{assets}";
window.SCENE = {scene};</script>
<script src="../editor/editor.js"></script>
</body></html>
"""

INDEX = """<!doctype html>
<html><head><meta charset="utf-8"><title>nvgx-profiling: design diagrams</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:32px auto;padding:0 16px;color:#1e1e1e}}
a{{color:#1971c2}} figure{{margin:24px 0}} img{{width:100%;border:1px solid #dee2e6;border-radius:8px}}
</style></head><body>
<h1>nvgx-profiling: design diagrams</h1>
<p>Interactive Excalidraw pages: pan, zoom and edit in the browser. Edits stay in your browser only;
use the menu to save a <code>.excalidraw</code> file. The docs are in the repository's
<a href="https://github.com/the-dsvolk/nvgx-profiling/tree/main/design">design folder</a>.</p>
{figures}
</body></html>
"""

FIGURE = """<figure><h2><a href="img/{name}.html">{label}</a></h2>
<a href="img/{name}.html"><img src="img/{name}.png" alt="{label}"></a></figure>"""


def main():
    figures = []
    for src in sorted(IMG.glob("*.excalidraw")):
        name = src.stem
        scene = json.dumps(json.loads(src.read_text()), separators=(",", ":"))
        scene = scene.replace("<", "\\u003c")  # keep "</script>" in labels from closing the tag
        out = IMG / f"{name}.html"
        out.write_text(PAGE.format(title=html.escape(name), assets=ASSETS, scene=scene))
        label = name.replace("-", " ").capitalize()
        figures.append(FIGURE.format(name=name, label=html.escape(label)))
        print(f"wrote {out.relative_to(DESIGN.parent)} ({out.stat().st_size // 1024} KB)")
    (DESIGN / "index.html").write_text(INDEX.format(figures="\n".join(figures)))
    print(f"wrote design/index.html ({len(figures)} diagrams)")


if __name__ == "__main__":
    main()
