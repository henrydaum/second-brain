description: Use the web browser from code (sdk.browse): open pages, find and click things, fill forms, sign in, and build reusable browser scripts.

# Use the browser

Second Brain has a real web browser (headless Chrome, Edge, Chromium or Brave). For a step or two,
use the `browser` tool: one action a call, and it answers with the page. For a task of many steps, or
one to do again, write Python, in `run_python` or in a saved script, through `sdk.browse`. Both reach
the same named tabs. Every action is judged before it
happens, and the person is asked first when it matters, so you never need to ask them yourself.

## The calls

```python
tab = sdk.browse.page("work")                 # the tab named work, opened if it is not
sdk.browse.navigate(tab, "https://example.com")   # waits for the page to load
page = sdk.browse.snapshot(tab)               # {title, url, items, text, notes}: what you can act on
sdk.browse.click(tab, "the Sign in button")   # by what it is in words, or by a ref: "e12"
sdk.browse.type(tab, "the search box", "blue mug", submit=True)
sdk.browse.wait_for(tab, text="results")      # or gone="Loading", url="/cart"; fails after timeout
sdk.browse.read(tab)                          # the page's text, or a part: read(tab, "the ingredients list")
```

Also: `find(tab, description)` returns the ref of what a description names, `click_at(tab, x, y)`
clicks a point (a canvas, a game), `drag(tab, "the slider handle", to="the right end")` or
`drag(tab, x=120, y=300, to_x=420, to_y=300)` presses, moves and lets go (a slider, a list to reorder, a
puzzle piece; points as a screenshot shows them), `select(tab, target, value)` picks from a drop-down,
`press(tab, "Enter", target="")` presses a key (where the focus is when no target; one character, "r",
for a page's shortcut or a game), `hover`, `scroll(tab, down=700)`, `resize(tab, 390, 844, mobile=True)` to see pages as a phone does
(`resize(tab, 0, 0)` for the usual size), `back`, `forward`, `reload`, `url`, `title`,
`screenshot(tab)` (a PNG's path), `upload(tab, target, path)`, `evaluate(tab, "() => ...")` for
JavaScript, `enter_secret(tab, target)`, `pages()` and `close(tab)`.

A target is a ref from the last `snapshot` ("e12"), what the element is in words, or a CSS selector
("css:#place-order"). Words cost a decision model call (about a tenth of a second) to find the element.
Prefer words: they still work when the page changes, and a ref does not. A selector is for a script
written for one page whose markup it knows: exact, free, and good across reloads. For `read`, words also
find a heading's section, a list or a table, not only what can be clicked.

## Waiting for a page that changes by itself

`wait_for(tab, until="() => ...")` waits until a JavaScript function returns something true, and returns
its value: `until="() => document.querySelectorAll('.result').length >= 10"`. With `steady=0.5`, it waits
until that value (or, with no `until`, the page's text) has stayed the same for half a second: an
animation over, a list done filling in, a game's board at rest. Prefer it to a loop of `evaluate` and
`time.sleep`: it is judged once, polls every 50 ms, and fails with `timeout` when the page never gets
there.

## Tabs

`run_python` runs each piece of code in a fresh process. A tab from `new_page()` closes when the code
that opened it ends, so use a named tab, `page("work")`, to carry on from one run to the next. It stays
open until `close(tab)`. `pages()` lists the named tabs.

## Showing the person, and handing over

The person sees the same tabs, live, on the browser page, and can use a tab there with their own mouse and keys
while you work. They can also open tabs of their own there (named "new tab", "new tab 2" and so on: `pages()` lists
them) and close yours. A tab of yours they closed opens again, empty, the next time you reach it by name. The browse
tool shows them a tab in the chat by itself, but a script does not: to show them the tab a script works in, put
this on a line of its own in your answer, before you run it:

```
![Filling in the application](/browser?tab=work)
```

It is drawn as a small live picture of the tab, and a click opens it full size in a popup over the chat. It stays
live, so show a tab once: after a step, say what changed rather than show it again. Only a named tab can be shown:
one from `new_page()` closes when your code ends.

When a step is theirs to take (a sign-in with a passkey or a code, a CAPTCHA, a choice only they can make, a last
look before something is sent), show the tab, say in one line what to do there, and end your turn. Don't wait in a
loop. Their next message says they are done. Take a `snapshot` then, and go on from what the page shows. When they
have used a tab since you last looked, the next snapshot's notes say so: look again before you act.

Running unattended (a scheduled job, or a task told so), nobody is there to hand a step to. Never show a tab or
wait for the person then. Stop at the step that needs them, and say in your report what it is.

## What the person is asked

The first time a tab goes to a site by its address, the person is asked. Following a link to another
page of the same site is free, and so is ticking a box or clicking into a field. Every other click, Enter,
piece of typing, upload or piece of JavaScript needs approval. The person is asked, or in the auto approval
mode the decision model judges it for them, with what they said in the conversation, and asks them only when
it would do one of these and they did not ask for it:

1. enter a secret or change who can get in (passwords, card or ID numbers, codes, sharing, roles, 2FA,
   letting an app in),
2. spend money (payments, orders, fees, anything that renews),
3. act in their name (messages, posts, reviews, accepting terms, signing, new accounts, official forms),
4. delete or end something (deletes and cancellations, free or not),
5. move data across or bring in software (uploads, personal details from elsewhere, downloads).

The person can answer "always", for that action on that site. When they refuse, the call raises
`sdk.Denied`: stop and tell them, don't look for another way. After the tool call, a note starting
`[browse]` follows its result: whether each approval was given or refused, and any secret they typed.
One given means they have already agreed, so don't ask them again. Typing changes nothing until it is sent,
so in the auto mode `type` asks only when the text is a secret or data from elsewhere, or when `submit=True`
sends it.
Say what you are doing plainly in your descriptions ("the Place order button"): the judging reads the
page itself, not your words, so a vague description only makes finding the element harder.

## Passwords and other secrets

Never type a password, card number or code yourself, and never ask the person for one in chat. Call
`sdk.browse.enter_secret(tab, "the password field")` (or `what="card number"`, `what="one-time code"`).
The person is asked for it, told the site and the field, and it goes straight into the page. You never
see it: it reads `(secret)` in everything `sdk.browse` returns. `type` refuses a password or card field.

## Scripts that build on each other

For anything you will do again, write a script in the workspace's scripts folder, and build bigger
ones out of smaller ones with plain imports:

```python
# scripts/steps.py: small steps, each a function taking sdk
def add_to_cart(sdk, tab, item):
    sdk.browse.click(tab, f"the Add to cart button for {item}")
    sdk.browse.wait_for(tab, text="in your cart")

# scripts/shop/main.py: a bigger task
from scripts.steps import add_to_cart

def main(sdk, items, shop="https://shop.example"):
    tab = sdk.browse.page("shop")
    sdk.browse.navigate(tab, shop)
    for item in items:
        add_to_cart(sdk, tab, item)
    return sdk.browse.read(tab, "the cart total")
```

Run it with `sdk.scripts.run("shop", items=["blue mug"])`. A script imports only the scripts beside it
in the scripts folder. Code in `run_python` cannot import them: it runs them with `sdk.scripts.run`.
Keep steps small and named for what they do, and use the decision model inside them for judgments an
`if` can't make (the skill use-decision-models): "is this the product page for a blue mug?"

## When something goes wrong

- `not_found`: the element is not on the page. Take a `snapshot` and look, or `wait_for` it first.
- `conflict`: something covers the element, usually a cookie banner or a pop-up. Close it first.
- `timeout` from `wait_for`: the page did not change as expected. Read it to see why.
- Notes in a snapshot say what the browser did by itself: answered a dialog, kept a pop-up in the tab.
- Use `sdk.browse`, not `sdk.browser`: the browser's own acting methods ask the person every time,
  since nothing judges them.
