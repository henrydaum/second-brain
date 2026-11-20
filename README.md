# Second Brain (rewrite)

A self-hosted AI agent built on a small *floor* — the plugin contract, the SDK,
the plugin manager, sandboxed boxes and the security policy — with everything
else as plugins. See docs/FLOOR.md for the design.

## Run

    python3 -m venv .venv && .venv/bin/pip install -e .[dev]
    .venv/bin/python main.py          # sets up the data folder (~/.local/share/second-brain), finds plugins, reports
    .venv/bin/python -m pytest        # tests

## Layout

    main.py          bootstrap
    floor/           the kernel (never imported by plugins)
    secondbrain/     what plugins import: Plugin, capability, SDK (stdlib only)
    bundled/         plugins and scripts that ship with the app
    templates/       a worked example plugin
    docs/FLOOR.md    the design
    tests/

Mutable data (database, installed plugins, the agent's workspace, logs) lives
outside the checkout: ~/.local/share/second-brain, or $SECOND_BRAIN_DATA.
Every path is defined once, in floor/paths.py.
