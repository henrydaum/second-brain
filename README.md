# Second Brain (rewrite)

A self-hosted AI agent built on a small *floor* — the plugin contract, the SDK,
boxes that plugins run in, the security policy and the loading and unloading of plugins —
with everything else as plugins. See docs/FLOOR.md for the map and
docs/BOXES.md for boxes.

## Run

    python3 -m venv .venv && .venv/bin/pip install -e .[dev]
    .venv/bin/python main.py          # loads every plugin, watches the plugin folders, runs until Ctrl-C
    .venv/bin/python -m pytest        # tests

On Windows use `py -3 -m venv .venv` and `.venv\Scripts\python` in place of `.venv/bin/python`.
On macOS, Python from python.org needs "Install Certificates.command" run once (in its
Applications folder), or every call to a model provider fails with a certificate error.

## Layout

    main.py          bootstrap
    floor/           the kernel (never imported by plugins)
    secondbrain/     what plugins import: Plugin, capability, policy, SDK (stdlib only)
    bundled/         plugins and scripts that ship with the app
    templates/       a worked example plugin and script
    demos/           the checkpoint demos
    docs/            FLOOR.md (the map), SDK.md and AGENT_GUIDE.md (writing plugins), POLICY.md,
                     BOXES.md, LIFECYCLE.md, LIMITS.md, PERFORMANCE.md, RETROSPECTIVE.md,
                     PLUGIN_TYPES.md (the design behind kinds; SDK.md "Kinds" is the reference)
    tests/

Mutable data (settings, installed plugins, the agent's workspace, logs) lives
outside the checkout: ~/.local/share/second-brain on Linux, ~/Library/Application Support/Second Brain
on macOS, %LOCALAPPDATA%\Second Brain on Windows; or $SECOND_BRAIN_DATA.
Every path is defined once, in floor/paths.py.
