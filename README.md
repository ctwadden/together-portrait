# Together Portrait

Can't all be home for the holidays? One family Christmas picture, made together:
the organiser picks a setting (by the tree, by the fireplace, snow day, thunder mugs), a size (4, 6, 8, 10 or 12 people; thunder mugs 2 or 4, adults only) and how many of them are kids, and sends one link; each person
taps a spot and adds a selfie from wherever they are. Faces are lined up and colour-matched
on the person's own device; only the cut-out face is uploaded.

- `index.html` + `engine.js`: the app (static, GitHub Pages).
- `scenes/{family,fire,snow,hug,cheers}N.webp` + `.json` (and `…NkK` versions with K kids, listed in `EXTRA` in `index.html`): the pictures and their face spots (made with `map.html`;
  `"kid": true` marks a child's spot, shown as "child" when picking spots).
- Glasses: `GLASSES` in `engine.js` are drawn frames snapped to the eyes (saved as part of the face piece). "Keep mine" keeps the
  selfie's own frames across the face; the part beyond the face or under the hat is still hidden.
- `scenes/plates/`: for "My hair" mode, per spot a hats-off patch (`key-i.webp`) and that person's own hat
  (`key-i-hat.webp`, put back on top when they keep their hat). Cut by `tools/plates.py <key> <plate.png>`
  from a whole-scene "everyone bareheaded" edit of the picture. Bump `V` in `index.html` after changing scenes.
- `apps-script/`: the backend (Google Apps Script web app). Stores each family's faces in a
  private Drive folder and deletes everything after Jan 15 (daily trigger; run `setup()` once).
- With no backend URL set (or `?mock`), the app runs in practice mode, saved in the browser only.
