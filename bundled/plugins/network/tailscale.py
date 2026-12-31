"""An address for this computer through Tailscale, which runs on it already: only the person's own devices reach it."""
import json

PROGRAMS = ("tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale")       # a Mac's App Store version is not on the path


def address(sdk, plugin: str, port: int) -> str:
    """Have Tailscale lead https on port 8443 to this port, and return the address. Asks the person once, for that and for
    the port to be listened on."""
    for program in PROGRAMS:
        try:
            sdk.approvals.pre_approve({"proc.run": [f"{program} status", f"{program} serve"], "net.listen": [f"{plugin}:{port}"]},
                                      asked_for="the network, to give this computer an address only your own devices reach")
            said = sdk.proc.run([program, "status", "--json"], timeout=20)
            break
        except sdk.Denied:
            raise
        except sdk.Failed:
            continue
    else:
        raise sdk.Failed("Tailscale is not installed on this computer (tailscale.com). It has to be on both", "not_found")
    try:
        status = json.loads(said["stdout"])
        name = status["Self"]["DNSName"].rstrip(".")
    except (ValueError, KeyError, TypeError):
        status, name = {}, ""
    if status.get("BackendState") != "Running" or not name:
        raise sdk.Failed("Tailscale is installed but not connected. Open it, sign in, and try again", "unavailable", True)
    served = sdk.proc.run([program, "serve", "--bg", "--https=8443", str(port)], timeout=20)
    if served["code"]:
        words = " ".join((served["stdout"] + " " + served["stderr"]).split())
        raise sdk.Failed(f"Tailscale did not do it: {words[:600] or 'it gave no reason'}", "unavailable", True)
    return f"https://{name}:8443"
