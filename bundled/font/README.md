# Second Brain Display

The font of Second Brain's titles, built from the lettering of its logo, which Charlotte Daum drew. Version 0.2.

- `SecondBrainDisplay.ttf` installs on a computer. The web app uses its own copy, `second-brain-display.woff2`, in `bundled/plugins/http/web/kit/v1/fonts/`.
- `specimen.html` shows the font. Open it in a browser and type over the big line.
- `build.py` draws every letter from the logo's measurements and writes both files. To run it: `pip install fonttools brotli skia-pathops shapely`, then `python bundled/font/build.py`. Second Brain itself needs none of these.

It has A to Z in both cases, figures and ASCII punctuation, and the accented letters of the main Western European languages. It has one weight.

Neighbouring letters join by themselves, as in the logo. That reads well from about 60 px up. Below that, turn it off with `font-feature-settings: "calt" 0`.

A page of a plugin has the font already: its `h1` is set in it, and so is any element with the class `sb-title`. In a page's own CSS it is `var(--sb-font-title)`.
