<img width="1280" height="640" alt="GitHubBanner" src="https://github.com/user-attachments/assets/28151dfe-7203-47b5-a0ae-c7d72c26bcf5" />

---

Second Brain is a self-hosted AI agent built like an operating system. This GitHub repository comes with two parts: the kernel and a set of bundled plugins. The kernel is like the operating system, while the plugins are like the apps that run on the operating system. For example, Second Brain comes with a Chat page, a File Explorer, and a Browser like any other operating system — and all of these are built using plugins. Plugins can communicate with each other and build on top of one another, but the kernel handles all of the security. The plugin system is highly modular, but there are no compromises because the kernel's security policy is equally modular. Security and modularity are the two cornerstones of Second Brain's design.

Second Brain comes with a set of bundled plugins that are an example of what can be built. The AI agent is a set of plugins, but everybody will have different preferences for what an AI agent should look like. It's possible to make new plugins by asking Second Brain in the Chat page. It will use its robust toolset to research, write the code, and even test the page using its browser. By changing the bundled plugins, it's possible to make a brand new AI agent. And although the kernel was built with AI agents in mind, that's not all it can be used for. It could be embedded into a video game, turned into a robot, and used as a backend for a website. Second Brain is like a general-purpose operating system, and what use would an operating system be, if it could only run Microsoft Word?

## What it looks like

https://github.com/user-attachments/assets/2ac7024a-9c10-4464-8ba5-4e04fb1b8a56

## What it does

**A browser you share with your agent.** The agent browses in a real Chrome on your computer, and you can watch the same tabs live from any device, right inside the chat. Step in whenever you like, to sign in or to solve a puzzle, and the agent is told what you did and carries on. Start on your laptop and take over from your phone with a tap.

**Autonomous work.** Hand a job to a helper and keep chatting while it works in the background. Ask for a reminder, or a report every morning at 8, and it arrives as a notification on your phone, even with the app closed.

**Self-improvement.** Ask for a new ability and the agent can write it as a plugin. The kernel loads it the moment the file is saved, with no restart. It can also build you pages, small apps that show up in the web app beside the built-in ones.

**Careful by default.** Before it visits a new website, touches a file outside its folder, or runs code it cannot see inside, it asks you. Say "always" once and it stops asking about that. Or turn on Auto mode, where a fast judge model answers the routine questions in your place and still brings the important ones to you.

**Any model you like.** Sign in with a ChatGPT plan and no API key, or use Claude, OpenAI, Gemini, OpenRouter, DeepSeek, Groq, Mistral, xAI, or a model running on your own machine through Ollama or LM Studio.

**And the rest of what an assistant needs.** Memory kept as plain notes you can read and edit, skills it writes down and follows again, MCP servers for Google integration, web search with no key needed, a file explorer and viewer, and backups of everything it changes.

It runs on Windows, macOS and Linux, and installs to your iPhone's home screen as an app.

## Install

You need [Python 3.12 or newer](https://www.python.org/downloads/) and [git](https://git-scm.com/downloads). For the browser, have Chrome, Edge, Brave or Chromium installed. That's all: there is no `pip install` and no `npm install`.

**macOS or Linux**

```bash
git clone https://github.com/henrydaum/second-brain
cd second-brain
python3 -m venv .venv
.venv/bin/python main.py
```

**Windows**

```powershell
git clone https://github.com/henrydaum/second-brain
cd second-brain
py -3 -m venv .venv
.venv\Scripts\python main.py
```

Then open **http://localhost:8765**, go to the **Models** page, and add a model. That's the only setup. Say hello, and ask Second Brain itself about anything else, such as *"what can you do?"* or *"how do I use you from my phone?"*

<details>
<summary><b>Rather have your AI coding agent install it?</b></summary>

Paste this into Claude Code, Codex, Cursor or any agent that can run commands on your computer:

```text
Install Second Brain (https://github.com/henrydaum/second-brain) on this computer for me.

1. Check that Python 3.12 or newer and git are installed. If anything is missing, tell me, then install it with the normal installer for my operating system.
2. Clone the repository into my home folder, or ask me where I'd like it.
3. Inside the clone, create a virtual environment named .venv.
4. Don't start Second Brain yourself, because it needs my terminal. Give me the exact command for my operating system to run main.py with the virtual environment's Python.
5. Tell me that once it runs, the web app is at http://localhost:8765, and the next step is to add a model on its Models page.

Don't change any of Second Brain's settings or files beyond these steps. If something fails, show me the error and explain it plainly.
```

</details>

<details>
<summary><b>Starting it when you sign in, with no window</b></summary>

The easy way is to ask Second Brain itself: *"start yourself whenever I sign in to this computer, with no window."* To do it by hand:

**Windows**

Save this as `start.pyw` in `%LOCALAPPDATA%\Second Brain`:

```python
import subprocess
import sys

python = sys.executable.replace("pythonw.exe", "python.exe")
main = sys.executable.replace(r".venv\Scripts\pythonw.exe", "main.py")
sys.exit(subprocess.call([python, main, "--no-repl"], creationflags=subprocess.CREATE_NO_WINDOW,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
```

Then, in PowerShell, from the folder you cloned:

```powershell
$action = New-ScheduledTaskAction -Execute "$PWD\.venv\Scripts\pythonw.exe" -Argument "`"$env:LOCALAPPDATA\Second Brain\start.pyw`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask "Second Brain" -Action $action -Trigger $trigger -Settings $settings
Start-ScheduledTask "Second Brain"
```

Don't point the task at `pythonw main.py`. It runs, but with no console to share, commands the agent runs can open a terminal window for a moment. The script gives Second Brain one hidden console that they all share. The settings matter too: by default, Windows stops a task after three days and won't start it on battery power.

**macOS or Linux**

Have launchd, or a systemd user service, run `.venv/bin/python main.py --no-repl`. No script is needed.

A restart keeps the way it was started. So after changing any of this, quit Second Brain and start it again.

</details>

<details>
<summary><b>Using it from your phone, and other notes</b></summary>

- **Your phone:** put [Tailscale](https://tailscale.com/) in front with `tailscale serve`, then set `http.public_url` and `http.secret_token`. Open it in Safari and choose Share, Add to Home Screen. Never publish the port to the open internet.
- **macOS:** Python from python.org needs "Install Certificates.command" run once (it is in Python's Applications folder), or calls to model providers fail with a certificate error.
- **Where your data lives:** settings, installed plugins, the agent's workspace and logs are kept outside the code, in `%LOCALAPPDATA%\Second Brain` on Windows, `~/Library/Application Support/Second Brain` on macOS and `~/.local/share/second-brain` on Linux.
- **Uninstalling:** quit it and delete two folders, the one you cloned and the data folder above. It installs nothing anywhere else.

</details>

## Under the hood

For developers, and anyone who wants to borrow ideas.

- **Zero dependencies.** Every line of Python, kernel and plugins alike, uses the standard library alone. The model backends speak each provider's API directly, with no vendor SDKs. The browser is driven over Chrome's DevTools protocol, with no Playwright. Phone notifications are encrypted and signed in plain Python. The web app is plain HTML and JavaScript with no build step and no npm, carrying only Preact and pdf.js in the repo. There is nothing to audit but the code you can read here.
- **A microkernel.** The kernel is about 10,300 lines of standard library Python. Everything else is a plugin in [`bundled/plugins/`](bundled/plugins): the agent loop, the conversation store, the model backends, the tools, the browser, and the terminal and web front ends. Any of them can be read, replaced or removed.
- **One call path.** Every call a plugin makes goes through a single dispatcher, which records the *chain*: who started the work (you, the kernel, or a plugin on its own) and every plugin it passed through. The security policy reads that chain and answers *free*, *ask* or *never*.
- **Trust comes from the code, not its claims.** The kernel reads a plugin's source without running it. Pure Python that only uses the SDK runs inline. Anything that reaches around the SDK is refused with the way to do it instead, and a library the kernel cannot see inside runs in its own subprocess, behind your yes. A plugin can tighten its own rules, never loosen them.
- **Live.** Save a plugin and it loads. Edit it and it reloads along with everything that depends on it. Delete it and it uninstalls cleanly.
- **Nobody home means no.** Scheduled work is marked unattended, and anything it would have asked you about is refused instead of left waiting.
- **Pinned by tests.** About 550 tests guard [twelve promises](tests/README.md) the kernel makes.

A whole plugin can be this small. Drop it in the workspace's `plugins` folder and the agent has a new tool, with no restart. The first time it reaches wttr.in, you are asked.

```python
from kernel import Plugin, capability

class Weather(Plugin):
    name = "weather"
    description = "Today's weather, for the agent."

    @capability("weather", kind="tool", label="check the weather")
    def forecast(self, sdk, city: str) -> str:
        """Today's weather in a city."""
        return sdk.net.http(f"https://wttr.in/{city}?format=3")["body"]
```

Read on in [docs/KERNEL.md](docs/KERNEL.md) (the map), [docs/SDK.md](docs/SDK.md) (writing plugins), [docs/POLICY.md](docs/POLICY.md) (the security policy) and [AGENTS.md](AGENTS.md) (working on the kernel).

## Track record

- 650+ stars on GitHub.
- Formerly sponsored by [Atlas Cloud](https://www.atlascloud.ai/).
- An earlier version outscored OpenClaw and Hermes on [harness-bench](https://www.harness-bench.ai/), 106 offline agent tasks. The [evaluation framework](https://github.com/henrydaum/second-brain-evals) and [full results](https://github.com/henrydaum/second-brain-eval-results) are public.
- That version also ran DOOM in a page the agent wrote.
- The current version solved 78 of 89 tasks (87.6%) on Terminal-Bench 2.1, for about $3 of model calls. The table is below, and [every transcript](https://github.com/henrydaum/second-brain-terminal-bench) is public.

Second Brain was rebuilt from the ground up as this kernel in November 2026.

The art direction is from my sister, Charlotte Daum.

### Terminal-Bench 2.1

89 tasks in a Linux terminal. Here is Second Brain among a selection of other results:

| Model                              | Harness                | Score                  | Cost of one run |
| ---------------------------------- | ---------------------- | ---------------------- | --------------- |
| **DeepSeek V4.1 Flash 1214** | **Second Brain** | **87.6% ± 3.5** | **$3**    |
| GPT-6 Astra                        | Codex                  | 87.4% ± 1.8           | $155            |
| DeepSeek V4.1 Flash (October)      | AgenC Core ¹          | 84.5%                  | $5              |
| Fable 5                            | Claude Code            | 83.8% ± 2.3           | $111            |
| GPT-5.5                            | Codex                  | 83.2% ± 2.2           | $412            |
| Fable 5                            | Terminus 2             | 80.5% ± 2.3           | $88             |
| Grok 4.5                           | Cursor CLI             | 79.3% ± 2.9           | $27             |
| Opus 4.8                           | Claude Code            | 78.9% ± 2.6           | $57             |
| DeepSeek V4.1 Flash (before 1214)  | Terminus 2 ²          | 74.5%                  | $9              |

**Disclaimer:** Each row is a model and a harness together, so it does not show how much either one adds. Second Brain's result is our own, from one attempt per task on December 21, 2026, and is not an official entry. Official entries make five attempts, and their costs are divided by five here. Second Brain ran in Auto mode at the model's default reasoning effort, and its cost includes the judge model's calls ($0.08). The other entries mostly used high or extra-high reasoning. Auto mode rejected 0.2% of tool calls.

Other rows are from the [official leaderboard](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1/latest) as of December 12, 2026, except ¹ [AgenC&#39;s own run](https://get.agenc.ag/terminal-bench/) and ² [Vals AI](https://www.vals.ai/benchmarks/terminal-bench-2-1).

## License

MIT. Built by Henry Daum.
