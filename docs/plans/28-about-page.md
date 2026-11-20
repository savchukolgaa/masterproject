# Plan: #28 Add About page with architecture diagram and limits

Status: Implemented
Issue: #28
Branch: feature/28-about-page

## Goal
Show users how the system works and where its predictions are valid. Acceptance:
- the About section shows the architecture diagram;
- validity limits and risks are listed (measured models, one laptop, CPU not predictable,
  GPU almost constant);
- available in uk and en.

Depends on #25 (merged). Content: `docs/design.md` section 3 (Architecture,
`docs/design.md:33-56`) and section 7 (Validity limits and risks, `docs/design.md:97-104`).

## Approach
Update: PR #39 was merged before implementation; the branch was rebased on `main`,
so `placeholder.about` was removed right away (no follow-up needed).

Static content only: no new endpoint, no new JS module, no model logic.

Conflict budget: PR #39 (#26) edits `index.html`, `app.js`, `style.css`, `en.json`,
`uk.json`, `api.js`, `tests/test_web.py`. To keep the merge trivial:
- touch only the `<section id="about">` block in `app/static/index.html`
  (`index.html:116-119`), which #39 does not change;
- leave `app/static/js/app.js` untouched (`about: null` stays; the router already shows the
  section, `app.js:9-14`, and `i18n.apply()` translates `[data-i18n]` everywhere,
  `i18n.js:46`);
- append CSS as one new block at the end of `style.css`, with its own small media query;
- add the `about.*` i18n keys as one block immediately before `"footer.bench"`, away from
  the `compare.*` / `recommend.*` keys #39 edits, and do not delete `placeholder.about`
  (see Open questions);
- new test in a new file `tests/test_about.py` instead of editing `tests/test_web.py`.

Diagram: inline SVG inside the About section (no image file, no Mermaid runtime, no CDN).
Nodes follow `docs/design.md:36-45`: Agent + tools -> Resource monitor -> SQLite
measurements -> Snapshot CSV -> Training pipeline -> Model store (joblib + metadata JSON)
-> predictor -> FastAPI -> Web page (uk/en), plus Snapshot CSV -> FastAPI. Laid out as two
rows (offline: measurement + training; online: predictor -> API -> page) so it fits at
phone width with `viewBox` + `width: 100%`. Node labels are `<text data-i18n="about.arch.*">`
so `i18n.apply()` translates them; colours use CSS variables (`var(--card)`, `var(--line)`,
`var(--acc)`) so dark mode works. `role="img"` + `aria-labelledby` pointing to a translated
`<title>`/caption.

Below the diagram: a short ordered list of the six layers (`docs/design.md:48-53`) and the
key rule "the web page and the API contain no model logic".

Limits card (reuse `.card` and `.notice` styles): items from `docs/design.md:99-104`:
1. valid only for the measured models (1.7B, 3B, 8B) and Ollama version from the design;
2. one laptop (i7-8565U, 16 GB RAM, GTX 1050 Max-Q, same text as `footer.bench`);
3. leave-one-model-out: no transfer to unseen model sizes; inputs outside training ranges
   are rejected;
4. CPU load is not predictable before a run (R² about 0.18), shown only as a range;
5. num_ctx 512 excluded (prompt truncation);
6. GPU memory is almost constant, so its high R² carries little information;
7. risks: retraining on bad data (schema checks, backup of previous models).

## Steps
- [x] 1. `app/static/index.html`: replace the placeholder inside `<section id="about">` with
  `<h1>`, an architecture card (inline SVG + layer list) and a limits card. Every visible
  string uses `data-i18n`. Check: open `/#about`, section renders, other sections unchanged
  (`git diff` touches only lines of that section).
- [x] 2. `app/static/i18n/en.json` and `uk.json`: add the `about.*` keys
  (`about.arch.title`, `about.arch.node.*`, `about.arch.caption`, `about.layers.*`,
  `about.rule`, `about.limits.title`, `about.limits.*`, `about.risks.*`) as one block before
  `footer.bench`. Ukrainian text for the UI; English mirrors `docs/design.md`. Check:
  `pytest tests/test_web.py::test_dictionaries_have_same_keys
  tests/test_web.py::test_every_page_key_translated`.
- [x] 3. `app/static/css/style.css`: append a small `/* About (#28) */` block: `.arch svg`
  sizing, node/edge styles via CSS variables, two-column layout for cards on wide screens,
  one column under 900px. Check: light and dark mode, phone width (no horizontal scroll).
- [x] 4. `tests/test_about.py` (new): `GET /` contains `id="about"` with an `<svg`, every
  `data-i18n` key inside the About section exists in both dictionaries, and the limits
  list mentions the four acceptance items (keys for measured models, one laptop, CPU, GPU
  present). Check: `pytest tests/test_about.py`.
- [x] 5. `app/README.md`: one line that the About section is static content from
  `docs/design.md` sections 3 and 7. Skip if it would collide with #39's README edits
  (keep it to a single appended line).

## Verification
- `ruff check .` and `pytest` (whole suite green).
- Run the app (`uvicorn app.main:app`), open `/#about`: diagram and limits visible; switch
  UK/EN and check every label in the diagram and list changes; check dark mode and
  ~375px width.
- `git diff origin/main --stat`: only the About section hunk in `index.html`, appended
  blocks in CSS/i18n, new test file.

## Open questions
- Unused `placeholder.about` key: resolved, removed (PR #39 was already merged).
- Model list and ranges from `/meta` instead of static text: kept static text from
  `docs/design.md`; the Calculator shows live ranges.
- Mermaid vs hand-written SVG: hand-written inline SVG with translatable labels.
- Ollama version: `docs/design.md:99` says 0.40.15, while `README.md` and
  `docs/lab_notebook.md` say 0.40.13. The page omits the version until the design
  document is corrected.
- CPU R²: the current metadata gives about 0.16 (design says about 0.18); the page says
  "below 0.2" so it stays true after retraining on similar data.
- Narrow screens: the diagram keeps a 640px minimum width and scrolls inside its card
  (`contain: inline-size`), so the page itself has no horizontal scroll.
