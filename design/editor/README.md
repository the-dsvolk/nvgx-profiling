# Shared Excalidraw editor for the diagram pages

The interactive pages in [`../img/`](../img/) (`*.html`) load this editor, so each page only carries its own
scene (~100–200 KB) instead of an 8 MB copy of the editor. GitHub Pages serves them from `main`:
<https://the-dsvolk.github.io/nvgx-profiling/design/>.

| File | What it is |
|---|---|
| [`editor.jsx`](editor.jsx) | The source: a small wrapper around the stock `@excalidraw/excalidraw` 0.18.0 component. It loads `window.SCENE`, keeps edits in the browser's `localStorage` (keyed by page and scene hash), trims the main menu and adds "Reset to exported version", and sets house-style defaults (Nunito, no roughness, thin strokes) |
| `editor.js` | `editor.jsx` bundled with Excalidraw 0.18.0 and React 19 by Bun (`--format=iife --minify`) so it runs as a classic script. No changes to Excalidraw itself |
| `editor.css` | Excalidraw 0.18.0's stylesheet; font URLs point at unpkg |

Excalidraw and React are MIT-licensed.

**Updating a diagram:** replace `../img/<name>.excalidraw` (and the PNG), then run
`python3 design/build_pages.py` to regenerate `../img/<name>.html` and `../index.html`, and commit. Pages
republishes when the change reaches `main`.
