description: Make generative art: a seeded piece as a page (flow fields, fractals, L-systems, attractors), PNGs saved to the workspace, and ASCII art for the chat.

# Make generative art

Use this when the person asks for generative or algorithmic art, a fractal, a pattern, a visual
toy, a picture made by code, or ASCII art. A piece is a page that draws from a seed: the seed is in
the page's address, so every picture has a link, comes back exactly, and is saved with a click.

## 1. Start from an idea, not from code

Before any code, write the person four or five sentences: what the piece is about (a process:
growth, erosion, flocking, interference, decay), its palette, how dense or sparse it is, what the
seed changes and what never changes. Give it a name. Let them steer here, where a change is cheap.
The algorithm serves the idea, not the other way round.

Borrow techniques freely, but not a living artist's recognisable look. If the person asks for
"something like" an artist, take the technique and make the rest your own.

## 2. Pick a technique

- **Flow field.** Noise gives each point an angle. Thousands of lines start at random and follow
  the angles, leaving faint strokes. Vary the noise scale, the line length, the palette. (The
  template draws one.)
- **Escape-time fractals.** Mandelbrot and Julia sets: repeat `z = z*z + c` and colour by how many
  steps z takes to escape. Smooth the bands with `n + 1 - log2(log|z|)`. Put the view (centre, zoom)
  in the address beside the seed. Work per pixel on an ImageData, a band of rows per yield.
- **L-systems.** Rewrite a string by rules (F becomes F[+F]F[-F]F), then draw it with a turtle:
  plants, Koch curves, dragon curves. Vary the angle, the depth and small random tilts.
- **Strange attractors.** Clifford or de Jong maps, such as `x' = sin(a*y) + c*cos(a*x)` and
  `y' = sin(b*x) + d*cos(b*y)`. Plot a few million points into a count grid, then draw the counts on a
  log scale. a, b, c and d come from the seed. Most values give dull pictures, so let the seed pick
  from ranges you have tried.
- **Reaction-diffusion.** Gray-Scott: two chemicals on a grid. The feed and kill rates choose spots,
  stripes or mazes. Run many steps per frame.
- **Packing and growth.** Circle packing (random candidates, keep those that fit), Poisson-disc
  scatter, differential growth, recursive subdivision of rectangles.
- **Tiles and fields.** Truchet tiles, Voronoi cells, wave interference, contour lines of noise.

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

What the template already does, so keep it:
- **Every random choice comes from R** (R.random, R.range, R.int, R.pick, R.chance, R.gauss and
  R.noise), made from the seed. Never Math.random in draw: the picture must come back exactly.
- **The seed is in the address** (?seed=42). Previous, next and random change it, and so do the
  arrow keys and the R key. The person can bookmark or share a picture they like.
- **The drawing has its own units** (1000 by 1000 in the template), scaled to fit the window, so
  the same seed draws the same picture on a phone and a monitor.
- **draw is a generator.** It yields every so often, and the page runs it a few milliseconds per
  frame, so the page stays responsive and the picture builds up as it is drawn. A page cannot use
  Web Workers, so heavy work must be sliced this way.
- **Save** sends the canvas to the plugin, which writes the PNG. A save is limited to 4 MiB, so a
  busy piece much larger than 2000 pixels square will not fit.

A page cannot load p5.js or any library from the web. Plain canvas does everything here. Use WebGL
only for per-pixel work too slow for ImageData, and write the shader inline.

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

    def julia(x, y):
        z, n = complex(x / 200 - 1.5, y / 200 - 1.5), 0
        while abs(z) < 2 and n < 60:
            z, n = z * z + complex(-0.8, 0.156), n + 1
        return (n * 4 % 256, n * 3 % 256, 255 - n * 4) if n < 60 else (0, 0, 0)

    sdk.fs.write_bytes("art/julia.png", png(600, 600, julia))

Pure Python is slow per pixel: 600 by 600 at 60 steps takes some seconds. Keep it modest, or use
the page.

## 6. ASCII art

ASCII art goes in the chat, in a code block so it stays aligned. Use only plain ASCII characters
(space to tilde): the terminal shows nothing else reliably, so no box-drawing, block shades or
emoji. Keep it within 80 columns.

Generate it with run_python rather than typing it out. Map a value (an escape count, noise, a
distance) to a ramp of characters from light to dark. A character is about twice as tall as it is
wide, so step twice as far down as across:

    ramp = " .:-=+*#%@"
    for row in range(24):
        line = ""
        for col in range(72):
            c = complex(-2.2 + col * 3.2 / 72, -1.2 + row * 2.4 / 24)
            z, n = 0, 0
            while abs(z) <= 2 and n < 60:
                z, n = z * z + c, n + 1
            line += ramp[int((n / 60) ** 0.5 * (len(ramp) - 1))]    # the root spreads the edge over the ramp
        print(line)

For a drawing (a cat, a banner, a diagram), draw it in a script as a list of strings, print it, and
check every line's width before you show it. For big lettering there is no figlet: write the
letters you need as a small font, five rows each, in the script.
