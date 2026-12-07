# Signrest Admin Dashboard — Foundation

The Overview page requires the Flask backend. Run `Backend/app.py` and open
`/admin-dashboard/` on that server; serving this page with a static file server
does not provide its API endpoint.

## Structure
- admin_dashboard.html — dashboard shell and Overview entry point
- accuracy.html — AI Accuracy & Logs, read-only model evaluations and predictions
- materials.html — Sign Materials, API-backed library with search, categories, details, add/edit/delete
- quiz_manager.html — Quiz Manager for questions built from the sign materials library
- cursor_settings.html — shared cursor effect catalog and user profile cover video
- profile.html — Profile Settings and account details
- css/style.css — shared styles and light/dark theme tokens
- css/profile.css — Profile Settings styles
- js/app.js — shared page controls, live Overview, and theme preference
- js/api.js — FastAPI connection adapter used by accuracy.html and materials.html
- js/materials.js — material library and editing controls (load before js/app.js on materials.html)
- js/quiz_manager.js — API-backed quiz question management
- js/profile.js — Profile Settings loading and form controls
- assets/images/mist.jpg — light mode cover photo
- assets/images/forest.jpg — dark mode cover photo
- assets/icons/ — 26 standalone SVG files, one per icon used in the interface

## Icons
The pages draw every icon inline from the `paths` list in js/app.js, so the icon
files in assets/icons are not loaded by the HTML. They are included so the same
set can be reused elsewhere (user-side pages, documents, email templates) without
redrawing them. Each file is a 24x24 stroke icon using `currentColor`, matching
the on-screen rendering.

## Scope
Overview, Quiz Manager, Feedbacks, AI Accuracy & Logs and Sign Materials are
connected to the Flask API. Cursor Effects still shows a coming-soon message.
Light mode uses sage and parchment; dark mode uses the original deep forest palette.
Theme choice is saved only in this browser's localStorage. Overview data comes
from the Flask `/api/admin/overview` endpoint and the configured MySQL database.
AI Accuracy & Logs does not use sample records or browser-stored records. The
model list comes from `Backend/config/ai_models.py` (the registry the loaders
read too) via `/api/admin/ai/models`; cards read the latest `model_accuracy` row
per model through `/api/admin/ai/evaluations`; the log is
`/api/admin/ai/prediction-logs` (paged, model + confidence filters) with details
and admin flags at `/api/admin/ai/prediction-logs/<id>`. Authentication uses the
existing application session. Translations are written to the `translations`
table by the translation endpoints themselves, so the log only ever shows real
predictions; corrections go to `prediction_feedback`. No AI training is added
here.

The 0.75 low-confidence threshold lives once, in `Backend/config/ai_models.py`.
Schema additions (nullable `model_version`/`latency_ms`, `eval_protocol`,
`prediction_feedback`) are applied at startup by `ensure_ai_logging_schema()` and
in `Diagrams/ER/migrations/2026-12-07_ai_accuracy_logs.sql`.
Profile Settings is reachable and loads the signed-in administrator's profile
from Flask. Profile edits, photo upload, and password changes still need
backend endpoints.
Sign Materials also contains no demo or cached records. It uses the existing sign_materials fields, including image_path (a public HTTP image path/URL, not a local disk path). No video or status columns are assumed. Changes are confirmed only after successful API responses. Images must be served by your existing app; file uploads are not included.
Quiz Manager uses the existing sign_materials library and creates the admin-only admin_quiz_questions and admin_quiz_options tables during Flask startup. It does not read or modify the learner quiz tables or endpoints.
Fonts use Google Fonts when online, with local serif/sans-serif fallbacks.
Existing Overview charts are vanilla JavaScript; Chart.js can be added during the analytics page step.
Future pages should reuse the shared styles and script, with a separate HTML page per module.

## Adding this to your existing Admin folder
Copy accuracy.html and materials.html alongside admin_dashboard.html, and replace the shared css/style.css and js/app.js with these versions. Also copy js/api.js and js/materials.js. In js/app.js, the overview entry in the files map is already 'admin_dashboard'; change it if your existing Overview file has a different name. Keep assets/images alongside these folders.

## Connect your FastAPI application

See FASTAPI_CONNECTION.md for the original mock response contract. The live endpoints are under `/api/admin/ai/*` and are listed above; the only schema change is the additive migration in `Diagrams/ER/migrations/`.

Default API base: /api/admin on the same host as the HTML pages. To use a different API host, add this before js/api.js in accuracy.html or materials.html (replace the example with your real URL):

```html
<script>window.SIGNREST_API_CONFIG = { baseUrl: 'https://your-api.example/api/admin' };</script>
```

Do not open accuracy.html or materials.html as file://; serve them using HTTP(S). No credentials belong in HTML or JavaScript. The pages assume an existing secure HttpOnly session cookie, send credentials with requests, and handle 401/403 responses. If your login uses a different method, adapt the request authentication in js/api.js to that existing login flow before connecting.
