description: Make generative art: a seeded piece as a page (flow fields, fractals, L-systems, attractors), PNGs saved to the workspace, and ASCII art for the chat.

# Make generative art

Use this when the person asks for generative or algorithmic art, a fractal, a pattern, a visual
toy, a picture made by code, or ASCII art. A piece is a page that draws from a seed: the seed is in
the page's address, so every picture has a link, comes back exactly, and is saved with a click. For a
graphic that belongs to Second Brain's own pages, in its own look, use draw-with-cells.

## 1. Start from an idea, not from code

Before any code, write the person four or five sentences: what the piece is about (a process:
growth, erosion, flocking, decay), its palette, its density, what the seed changes and what never
changes. Give it a name. Let them steer here, where a change is cheap.

Borrow techniques freely, but not a living artist's recognisable look. If the person asks for
"something like" an artist, take the technique and make the rest your own.

## 2. Pick a technique

Any of the usual ones works on a page: flow fields (the template draws one), escape-time fractals,
L-systems, strange attractors, reaction-diffusion, circle packing, Truchet tiles, Voronoi cells.
What matters here is how each meets the page:
- Per-pixel work (fractals, reaction-diffusion) goes into an ImageData, a band of rows per yield.
- A fractal's view (centre and zoom) goes in the address beside the seed, so a zoom has a link too.
- Most parameter values give dull pictures. Let the seed pick from ranges you have tried, not from
  anything at all.

## 3. Build it from the template

The template in this skill's folder (use_skill names it) is a whole plugin:

    template/plugin.py               the plugin "art", with save(): a picture a page drew, written
                                     to art/<name>-<seed>.png in the workspace
    template/pages/piece/index.html  the page: the canvas and a bar (previous, next, random, save)
    template/pages/piece/app.js      seeded randomness and noise, the seed in the address, drawing
                                     in slices, resizing, saving, and PIECE, the part you replace

Each piece is a page of one plugin, so they live together:

1. The first time, copy plugin.py to plugins/art/plugin.py in the workspace (read_file, then
   write_file). If plugins/art/ is already there, keep it.
2. Copy the page to plugins/art/pages/<piece>/, named for the piece ("tide-lines"). Change its
   `<title>` and `<meta name="description">`.
3. In app.js, replace PIECE: its name, its size in its own units, its background, and draw.

Keep what the template already does, and why:
- **Every random choice comes from R**, made from the seed, never from Math.random, so a picture
  comes back exactly. The seed is in the address (?seed=42), so a picture can be bookmarked.
- **The drawing has its own units**, scaled to fit, so a seed draws the same picture on any screen.
- **draw is a generator**, run a few milliseconds per frame, because a page has no Web Workers and
  must stay responsive. Heavy work yields often.
- **Save** writes the PNG through the plugin, up to 4 MiB (about 2000 pixels square for a busy
  piece). A page cannot load p5.js or any other library from the web: plain canvas is enough, and
  WebGL with an inline shader for per-pixel work too slow for ImageData.

## 4. Check it, then show it

1. info(topic="plugins", name="art") must say active.
2. Tell the person the address, /art/<piece>, and ask them to open it. Errors the page throws are
   in Second Brain's log, on lines that start "the page /art/<piece> failed:".
3. Look at it yourself: ask them to press Save on a seed they like, then read the PNG with
   read_file. It is shown to you, if the model takes pictures. Judge it against the idea from
   step 1. That it draws at all proves little.
4. Show a saved picture in the chat with `![tide lines, seed 42](art/tide-lines-42.png)` on a line
   of its own.

Try at least five seeds before you call a piece done. A piece that looks good on one seed and dull
on most needs narrower ranges.

## 5. A PNG without a page

For a scheduled job ("a new picture every morning"), or a picture with no page to open, write the
PNG from run_python. There is no imaging library, but the standard library can write a PNG:

    import struct, zlib

    def png(width, height, pixel):                    # pixel(x, y) answers (r, g, b), each 0 to 255
        rows = b"".join(b"\x00" + bytes(c for x in range(width) for c in pixel(x, y)) for y in range(height))
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))

    sdk.fs.write_bytes("art/julia.png", png(600, 600, julia))     # julia(x, y): your colour function

Pure Python is slow per pixel: 600 by 600 at 60 steps of a fractal takes some seconds. Keep it
modest, or use the page.

## 6. ASCII art

ASCII art goes in the chat, in a code block so it stays aligned.
- Only plain ASCII characters, space to tilde: the terminal shows nothing else reliably, so no
  box-drawing, block shades or emoji. Keep it within 80 columns.
- Generate it with run_python rather than typing it out: map a value (an escape count, noise, a
  distance) to a ramp from light to dark such as " .:-=+*#%@". A square root of the value spreads
  the detail across the ramp better than the value itself.
- A character is about twice as tall as it is wide, so step twice as far down as across.
- For a drawing (a cat, a banner), build it in a script as a list of strings, print it, and check
  every line's width before you show it. There is no figlet: for big lettering, write the letters
  you need as a small font, five rows each, in the script.
