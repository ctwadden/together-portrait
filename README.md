# Together Portrait

Can't all be home for the holidays? One family Christmas picture, made together:
the organiser picks a picture (4, 6, 8, 10 or 12 people) and sends one link; each person
taps a spot and adds a selfie from wherever they are. Faces are lined up and colour-matched
on the person's own device; only the cut-out face is uploaded.

- `index.html` + `engine.js`: the app (static, GitHub Pages).
- `scenes/familyN.webp` + `.json`: the pictures and their face spots (made with `map.html`).
- `apps-script/`: the backend (Google Apps Script web app). Stores each family's faces in a
  private Drive folder and deletes everything after Jan 15 (daily trigger; run `setup()` once).
- With no backend URL set (or `?mock`), the app runs in practice mode, saved in the browser only.
