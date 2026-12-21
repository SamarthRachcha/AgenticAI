# Financial AI Assistant — Frontend (React + Vite)

Simple chatbot UI for AgenticAI. It talks to the Flask backend in `../app.py`
via `POST /ask` (`{"query": "..."}` → `{"response": "..."}`).

## Run (dev)

You need two terminals:

```bash
# Terminal 1 — backend (from the AgenticAI repo root)
export GOOGLE_API_KEY="your-key"      # required; see ../CONTEXT.md
export NEWS_API_KEY="your-key"        # optional, for real headlines
python app.py                          # http://127.0.0.1:5000

# Terminal 2 — frontend
cd frontend
npm install                            # first time only
npm run dev                            # http://localhost:5173
```

Open http://localhost:5173. In dev, Vite proxies `/ask` to Flask on port 5000
(see `vite.config.js`), so no CORS or hardcoded backend URL is needed.

## Build (production bundle)

```bash
npm run build    # outputs dist/
npm run preview  # preview the production build locally
```

If you deploy `dist/` separately from the backend, set `VITE_API_URL` (see
`.env.example`) to the backend's `/ask` URL before building.

## Structure

- `src/App.jsx` — chat state, send/clear logic, suggestion chips, API call
- `src/App.css` — chat styling (dark gray-to-black theme; only user messages have bubbles)
- `src/main.jsx` — React entry point
- `vite.config.js` — React plugin + dev proxy for `/ask`
