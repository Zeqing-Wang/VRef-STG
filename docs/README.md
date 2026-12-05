# VRef-STG Project Page

Static homepage for **VRef-STG: Precise Spatio-Temporal Grounding with Visual Reference**.
Deployable with GitHub Pages (project site or `/docs` folder).

## Contents

- `index.html` — project page
- `static/` — CSS, JS, images, and compressed demo case videos
- `.nojekyll` — lets GitHub Pages serve paths starting with `_` / skip Jekyll processing

## Update the arXiv link

Search `index.html` for:

```html
<!-- TODO: set ARXIV_URL when available -->
```

Then:

1. Replace the disabled **Paper (coming soon)** button with an active link to the arXiv abs/PDF page.
2. Optionally add `eprint` / `url` fields to the BibTeX block (also marked with a TODO).

## Optional full demo video

The official 1080p demo was not bundled here (transfer optional). To add it:

1. Transcode to H.264 yuv420p +faststart (keep well under 100&nbsp;MB).
2. Place it at `static/videos/demo.mp4` (and an optional `demo-poster.jpg`).
3. Uncomment / add a **Demo** section above **Qualitative Cases** in `index.html`.

## Deploy as a standalone GitHub Pages repo

```bash
# from this folder
git init
git add .
git commit -m "Add VRef-STG project page"
# create repo e.g. VRef-STG-project-page, then:
git branch -M main
git remote add origin git@github.com:Zeqing-Wang/VRef-STG-project-page.git
git push -u origin main
```

In the repo **Settings → Pages**:

- Source: **Deploy from a branch**
- Branch: `main` / root (or `gh-pages` if you prefer)

Site URL will be:

`https://zeqing-wang.github.io/VRef-STG-project-page/`

All asset paths are relative, so a project-pages subpath works.

## Deploy as `/docs` in the code repo

Copy this folder’s contents into `docs/` of [VRef-STG](https://github.com/Zeqing-Wang/VRef-STG):

```bash
cp -R index.html static .nojekyll README.md /path/to/VRef-STG/docs/
```

Then enable Pages with source branch `main` and folder `/docs`.

Site URL:

`https://zeqing-wang.github.io/VRef-STG/`

## Local preview

```bash
python3 -m http.server 8000 --directory .
# open http://localhost:8000
```

## Notes

- Case videos are re-encoded H.264 for browser playback.
- Paper figures are cropped from the preprint PDF. Table 2 is rendered as HTML from the paper values (citations omitted).
- No analytics or third-party trackers are included.
