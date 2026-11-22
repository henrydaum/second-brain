*Historical: a plan or research note from when this was decided. Where it and the code disagree, the code and SDK.md / POLICY.md / BOXES.md / LIMITS.md are right.*

# Install and load: what DeepSeek and Cordis mean, and what we should build

For checkpoint 3. Sources: the Cordis and DeepSeek Harness code you uploaded,
and the Cordis paper. Longer notes: ~/research/cordis.md, dsh-persistence.md.

## The short answer

Install and load are two different jobs, done by two different programs.

- **Install** puts a plugin on disk, with the packages it needs, and records
  that it should run. It happens once and survives a restart.
- **Load** brings an installed plugin to life in memory. It happens at every
  start, and again whenever the plugin's code or its requirements change.

Uninstall undoes install. Unload undoes load. A plugin can be installed and
not loaded; it can never be loaded and not installed.

## How DeepSeek and Cordis do it

**Cordis, the kernel, knows only load and unload.** It keeps nothing on disk.
Each plugin instance has a state, and your list is right: PENDING, LOADING,
ACTIVE, UNLOADING, with FAILED for a load that threw and DISPOSED for an
instance that is gone for good. It is a true state machine, and one rule
drives it: a plugin runs only while everything it requires is provided by an
ACTIVE plugin. When a provider appears, its waiting dependents load. When it
goes, they unload first, then it does. When it is replaced, only the plugins
that used it restart.

**The Harness's plugin manager does install and uninstall.** It sits above
Cordis. To install, it runs the package manager (pnpm) to fetch the plugin
and its dependencies, then adds the plugin's name to a list in the profile's
package.json. To uninstall, it removes the name, lets Cordis unload the
plugin, and runs pnpm again to remove the package. There is no install log;
the list and the lockfile are the whole record. A third switch, enable and
disable, keeps a plugin installed but tells Cordis not to load it.

**Two watchers connect them.** One re-reads the list and the settings when
they change, and asks Cordis to load, update or unload entries. The other
(hot reload) watches the source files of loaded plugins and swaps new code
into the running instance. Neither watches a folder for new plugins: in the
Harness a plugin arrives by being installed, not by being dropped in.

## Your picture, checked

Your three events are right, and they are what Cordis does once it is told of
a change. Your calculator example is right too. Four refinements:

1. **The folder is our list.** The Harness keeps a list of names; we let the
   workspace folder be the list. A file appearing is the request to install.
   This is simpler, and it suits an agent that writes its own plugins.
2. **Install is more than pip.** It is everything done once: validate the
   code, get the user's consent for libraries Second Brain cannot see inside,
   install the pip packages, and write the record. Load repeats none of it,
   except a cheap re-validation, because the file may have changed.
3. **"Installed but not loaded" has four causes:** the app is not running; a
   requirement is missing (PENDING); the last load failed (FAILED); or the
   user switched the plugin off.
4. **An edit is unload, then load, of the same plugin** — plus a partial
   reinstall if its pip list changed. Plugins that depend on it restart only
   if what it provides changed; the simple first version restarts them always.

## What to build

| part | its one job |
|---|---|
| **Registry** | Knows every plugin: its files and their hashes, its install record, its state. Kept in plugins.json, so it survives a restart. |
| **Watcher** | Watches the active workspace's plugins folder. Compares what is there with the registry and reports three events: added, changed, removed. It decides nothing. |
| **Manager** | The only part that changes a plugin's state. It installs and uninstalls, and it runs the state machine: loads what is ready, in dependency order; unloads dependents before their provider; updates the SDK of the boxes affected. |

At startup the manager reads the registry and loads what is installed; the
watcher then reports what changed while the app was off. The active workspace
becomes a floor setting, and the watcher follows it when it changes.

## Three decisions for you

1. **Consent at install.** pip runs other people's code, and at startup nobody
   is there to approve it. I suggest a new plugin that needs pip packages or
   unapproved libraries waits as "not installed" until the user says yes;
   plugins that need neither install and load unasked.
2. **Uninstall and pip.** When a plugin is removed, do we remove its pip
   packages? The Harness does. I suggest we remove only those no other
   installed plugin lists.
3. **The record.** The spec says SQL; we agreed the floor keeps no database.
   I suggest plugins.json, written whole and atomically, as the Harness does
   with its own files.
