description: Draw a graphic, diagram, animation or a page's icon (its mark) in Second Brain's own look: cells and even lines, teal and green. Has code and a slop review.

# Draw with cells

Use this when a page of Second Brain's web app needs a drawing: a picture of its data, a diagram, an
empty place, a moment worth showing. For art that stands by itself, use make-generative-art.

Second Brain's look comes from one poster: flat teal, pale cells, a little green, and heavy lettering
whose letters grow into each other. It is the same everywhere because every drawing is made of the
same cells and each part of it means one thing. Slop is the opposite: decoration that could sit in
any app and says nothing in this one.

## 1. Decide that it should be drawn

Finish this sentence before anything else: "At a glance it shows the person that ...". If the ending
is a mood ("it feels alive") or repeats the heading, do not draw it.

- One drawing to a page, where the eye goes first. Never one on every row of a list.
- Leave alone the places for reading and working: a chat, a table, a form, a file.
- What is seen many times a day must be quicker and quieter than what is seen once.
- Look for what is there already. An empty page has one: `<${Empty} drawing title="No plants yet">`.
  An agent at work has `<span class="sb-working">`. A title's lettering is the class `sb-title`.

## 2. Agree on the idea in words

Offer two or three ideas, a few sentences each, and say what every part stands for. The best ones
borrow something cells really do, so the picture explains itself. The drawing over an approval is a
signal passing from cell to cell and stopping at a gap: each cell is a plugin, and the gap is the
kernel, waiting for the person. Nobody has to be told.

It has to get the gist across, not every detail. If it needs a sentence under it to be understood,
change the drawing or drop it.

Then make a mock-up of the idea they pick, with real data, before it goes into a page they use. Taste
is theirs: what you like and they find busy goes.

## 3. The parts, and what each one means

| part | means | how |
|---|---|---|
| teal ground, flat | Second Brain itself | `var(--sb-live)` |
| pale cell with a nucleus | a thing: a plugin, a plant | `light-dark(#c4dadc, #123b41)` |
| green cell | the person, or what is theirs or chosen by them | `var(--sb-you)` |
| white cell (black in the dark) | what the drawing is about, or a page | `var(--sb-bg)` |
| dark cell, hollow nucleus | turned off | look "off" |
| red cell | failed | `var(--sb-bad)` |
| outline and nothing in it | an empty place | look "empty" |
| faint cell, no nucleus | only surroundings | look "beside" |
| small bead between two cells | something passed through on the way | |

Green for decoration, or red for emphasis, breaks it for every other drawing. Everything outside the
drawing stays black, white and grey.

The frame is a plain rectangle with hard edges and the cells are soft inside it. Buttons and lists
around it stay square and change at once. Only what is alive moves softly.

Words in a cell are the names of things, one to three of them, never explanations. A label under
about 11 px is left out rather than shrunk.

## 4. Draw it

`template/`, in this skill's folder, is a page that works: plants, the driest the largest.

    cells.js     the cells: how they lie, their walls, their movement
    cells.css    their looks, light and dark
    app.js       an example page, with the same facts in a list under the drawing
    index.html

Copy cells.js and cells.css beside your page's app.js (write-a-page says how a page is made), then:

    import { cells } from "./cells.js";
    const drawing = cells(box, { says: "Five plants. The cactus is the driest." });
    drawing.show([{ id: "cactus", label: "Cactus", size: 4 }, { id: "ivy", label: "Ivy", size: 1, look: "mine" }]);

Call show() again when the data changes: cells grow, shrink, come and go, and push each other as they
do. It suits up to about 40 things. It draws nothing at rest, shows the result at once to a person
who asked for less motion, and starts again when the box changes size.

For something else (a branch, two cells joining, a cell that takes something in), import
/kit/v1/shapes.js: shapes put into one field are one where they touch. Its first lines are an example.
The web app's own drawings show what it can do, in bundled/plugins/http/web/shell/ in Second Brain's
folder: drawings.js (a molecule taken into a cell, a fiber that breaks and heals), signal.js (a chain
of cells), and threads.js in the chat plugin's page (many threads joining into a few). scenes.js there
divides and dissolves a cell. A page cannot import those, so read them and copy the part you need.

What makes it look grown rather than generated:
- **Unequal.** Sizes differ, by the data if possible. Equal cells make a honeycomb, and a ring of them
  round one in the middle makes a daisy.
- **Shaped by its neighbours.** Walls keep one thickness and curves answer each other. Ovals
  scattered on a ground are only blobs.
- **Cut off by the frame**, so it is a piece of something larger. Close a shape at the frame's edge,
  or it fills the wrong way round.
- **Solid.** A branch is at least 5 px thick, and thicker where it ends. Thin ones look like spiders.
- **Barely uneven.** An edge that strays 3 or 4 percent is alive. More is a potato.
- **Always the same.** Use chance(id), never Math.random, so it is the same at every visit.

### A page's mark

A page may have a mark beside its title: one line that says what the page is for. Backups has a loop that
comes back to where it was, Skills a knot, MCP servers two loops linked, Network
three arms that take hold of each other. Keep it in mark.js beside app.js
as path data, and hand it to the kit, which gives it its size, width and color:

    export const mark = ["M50 95C...", ...];              // running mark.py prints a whole one: a sprout
    <${Page} title="Plants" mark=${mark}>
    <${Empty} mark=${unfinished} title="No plants yet">

1. Say in a few words what the page does, then find the line that does the same. Not the thing every app
   has for it: if it could be in an icon set (a folder, a gear), leave it out. A page without a mark is fine.
2. Put 8 to 20 points along it, in a box of 100 x 100, 5 in from the edges, and more of them where it turns.
   line() in this skill's mark.py makes the smooth curve through them: line([(5, 70), (30, 70), ...]), or
   line(points, closed=True) for a loop.
3. Draw it large and look, then at 64 px, its size on a phone. Move the points and look again. Three or four
   rounds is usual.

- One line if it can be, two or three at most. Large curves that cross themselves where they like. Its ends
  are cut square. No fills, no straight outlines.
- The line is 7 thick: a loop is at least 24 across and lines that do not touch are 14 apart, or they clog.
- Ask what else it looks like. Two curled hooks read as "96", a loop with crossed ends as an awareness
  ribbon, a fold in a circle as a bitten apple, two loops on a stem as genitals. If you see something else once, so will everyone.
- On an empty page the same line is not finished yet: a loop still open, a knot not tied, a sprout with
  one leaf. The page then has that one, large, and none beside its title. It must be a shape too, not only
  a scrap of the whole.
- It never moves. It is on the page itself, not in lists, buttons or the map.
- Its place is the title's right end, so a button goes beside the heading of the list it adds to
  (`actions` on Section), not beside the title.

A line drawn on the page takes its color from the look, `var(--sb-line-art)`: teal in the light, green in
the dark. Green still means the person's wherever it fills a cell.

## 5. Move it only to say something

- Something moves because something happened, once, and then it is still. No pulsing, drifting,
  breathing or looping. Cells on Home that lit up as plugins worked were taken out after a day: it
  was not clear why they changed.
- One event is under about a second. A small overshoot makes it soft, a second bounce makes it a toy.
- Nothing waits for it. Send the answer, open the page, free the buttons, and let the drawing finish
  behind. A tab out of sight draws no frames, so never let anything depend on an animation's end.
- If the drawing fails, the page works without it: catch the error and log it.
- Pointing at a part may tell more (its name), but a phone has no pointer. Let a tap do the same, and
  never hide something needed there. Holding a finger down is a bad way in: it fires while scrolling.

## 6. Look at it

Take pictures with the check-a-page skill, on a desktop and a phone, light and dark. For anything that
moves, also take pictures during it (about 0.1, 0.3 and 0.6 s in): the end can be right and the way
there broken. Then try the awkward data: nothing, one thing, forty, a very long name, all the same size.

Look at each picture and answer honestly:

1. Cover the words. Can you still tell what it is about? If not, it is wallpaper.
2. Would it fit any other app as well? Then it is not Second Brain's.
3. Is any color, shape or movement there without a meaning? Take it out and look again. If nothing is
   lost, leave it out.
4. Is any of these in it? Gradients, glows, blurs, shadows, glass, sparkles, stars, robots, brains,
   circuits, dots joined by thin lines, floating particles, purple, emoji, a rounded card round it.
   They are what a model draws when it has no idea. Go back to step 2. (The one brain is the line drawing
   at the foot of Home, which the owner chose. Do not add another.)
5. Is every word readable on what is behind it, at every moment, in the dark too?
6. Does it still please at the tenth look, or is it in the way?

Fix what you find, take the pictures again, and only then show the person. Say what you looked at and
what you did not, such as a real phone.

## Mistakes to avoid

- Adding. When a drawing is not good, the first thing to try is taking something away. A faint neuron
  behind the empty chat was handsome, and still too busy: the lettering alone was better.
- Making a neat grid of it. Tiles with initials in the brand's colors were turned down for Home at
  once. The map of uneven cells, holding the same facts, became the picture of the whole app.
- Carrying a good idea everywhere. The cells work on Home because the settings page has none.
- Celebrating. Something new or finished may be shown once, small. It is a tool, not a game.
- Drawing only the usual case. The long name and the empty list are what people see on day one.
- Loose ends that hang down. Branches cut back looked like dripping slime, and a molecule with two
  legs like wet paint. Threads that join, and balls that fuse, were right.
- Showing that something happens without saying what. A line on Home that swung like an oscilloscope
  whenever anything ran was handsome, and was taken out the same day: nobody could tell what it meant.
- Judging from the code. Shapes that are right in numbers are often wrong to the eye.
