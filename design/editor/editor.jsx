// Local Excalidraw editor for diagrams made by export.cjs.
// Each <name>.html sets window.SCENE (an .excalidraw file object) and loads this bundle.
import React from "react";
import { createRoot } from "react-dom/client";
import { Excalidraw, MainMenu } from "@excalidraw/excalidraw";

const scene = window.SCENE || { elements: [], appState: {}, files: {} };

// Edits persist in localStorage, keyed by page path + content hash, so a re-exported
// diagram starts fresh instead of showing stale edits.
function hash(s) { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return (h >>> 0).toString(36); }
const KEY = "excalidraw-local:v2:" + location.pathname + ":" + hash(JSON.stringify(scene.elements));
let saved = null;
try { saved = JSON.parse(localStorage.getItem(KEY) || "null"); } catch {}

const initialData = {
  elements: saved?.elements ?? scene.elements,
  appState: { ...(scene.appState || {}), viewBackgroundColor: "#ffffff", currentItemFontFamily: 6, currentItemRoughness: 0, currentItemStrokeWidth: 1 },
  files: scene.files || {},
  scrollToContent: true,
};

let timer;
function onChange(elements) {
  clearTimeout(timer);
  timer = setTimeout(() => {
    try { localStorage.setItem(KEY, JSON.stringify({ elements: elements.filter((e) => !e.isDeleted) })); } catch {}
  }, 500);
}

function App() {
  return (
    <div style={{ height: "100vh" }}>
      <Excalidraw excalidrawAPI={(api) => { window.excalidrawAPI = api; }} initialData={initialData} onChange={onChange} name={document.title}>
        <MainMenu>
          <MainMenu.DefaultItems.LoadScene />
          <MainMenu.DefaultItems.SaveToActiveFile />
          <MainMenu.DefaultItems.Export />
          <MainMenu.DefaultItems.SaveAsImage />
          <MainMenu.Item onSelect={() => { localStorage.removeItem(KEY); location.reload(); }}>
            Reset to exported version
          </MainMenu.Item>
          <MainMenu.Separator />
          <MainMenu.DefaultItems.ClearCanvas />
          <MainMenu.DefaultItems.ToggleTheme />
          <MainMenu.DefaultItems.ChangeCanvasBackground />
        </MainMenu>
      </Excalidraw>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
