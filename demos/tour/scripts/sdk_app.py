"""SDK tour, last scene: the app itself — sdk.app. Both methods always ask the
person, whatever the approval mode. The driver runs one entry at a time and
looks, after each, at whether the floor was told to stop."""


def restart(sdk):
    """Ask to restart; answers what came back, or the refusal's code."""
    try:
        return sdk.app.restart()
    except sdk.Denied as e:
        return "refused: " + e.code


def shutdown(sdk):
    """Ask to shut down; answers what came back, or the refusal's code."""
    try:
        return sdk.app.shutdown()
    except sdk.Denied as e:
        return "refused: " + e.code
