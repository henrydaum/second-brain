"""The kernel: the part of Second Brain that plugins cannot replace (docs/KERNEL.md).

This file is the one door plugins may import through: 'from kernel import Plugin,
capability'. It and the five files it reaches (plugin, sdk, and, for a box, sandbox,
wire, loader) are stdlib-only and the only kernel code that runs inside a box. The
validator refuses every other kernel module in a plugin's or script's imports.
"""
from kernel.plugin import Plugin, capability, observe, policy
from kernel.sdk import SDK, Denied, Failed, Handle, handle, when_closed

__all__ = ["Plugin", "capability", "observe", "policy", "SDK", "Denied", "Failed", "Handle", "handle", "when_closed"]
