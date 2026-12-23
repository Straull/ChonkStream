# Security policy

## Threat model

[docs/SECURITY-MODEL.md](docs/SECURITY-MODEL.md) says in detail who might attack, what is protected and what is not.

ChonkStream is a local, single-user inference engine. Its design assumptions:

- `nc serve` and the chat-page relay bind to **127.0.0.1** by default and are meant to be used by the person sitting at
  the machine. Opening the server to other computers is an explicit choice of the user (`--allow-remote`). It then
  needs a key, and tools, chats and settings stay closed to other computers until each is opened by its own option. This
  is a first lock over plain HTTP, without user accounts: for a trusted network, not for the public internet.
- Inputs that are treated as untrusted and must never crash the engine, run code, read or write files outside the
  places the user chose, or reach the network: HTTP requests to the local server (including from web pages open in a
  browser on the same machine: cross-site requests), prompts, images and files sent through the API, session and
  workspace files.
- Trusted: the model checkpoint and the expert files the user chose to load, the command line, and the machine
  itself. A malicious checkpoint is out of scope beyond "the loader refuses malformed files with an error".
- Text that the model reads (web pages, files, results of tools, descriptions of MCP tools) is untrusted. It must not
  make the engine run a program, read or write a file, or send a request without the approval that the settings
  require.
- The engine sends nothing anywhere by itself: no telemetry, no update check. Its web tools and MCP servers use the
  network only when the user turns them on and allows them. Downloads (toolchain, NVRTC, weights, releases) happen
  only in `install.ps1`, `tools\setup_toolchain.ps1`, `tools\get_nvrtc.ps1` and `update.ps1 -Fetch`, after the user
  confirms, with checksums where the source publishes them.

In scope, for example: a request that crashes the server or makes it read a file it should not, a web page that can
drive the local server from a browser, a request from another computer that gets past the key or reaches a part that was not
opened, a path traversal in the workspace store, the engine opening a network
connection on its own, a program that leaves the sandbox or reaches the network from it, a tool call that runs without
the approval it needs, private text that leaves through an address the network exit should refuse.

## Reporting a vulnerability

Please report privately, not in a public issue: use GitHub's **private vulnerability reporting** (the "Report a
vulnerability" button in the Security tab of the repository). Include what you did, what happened, the version or
commit, and, if you can, a minimal reproduction.

## What to expect

This is a spare-time project maintained by one person. I will try to acknowledge a report within a week and to fix a
confirmed issue in the next release, and I will credit you in the changelog unless you prefer otherwise. Only the
latest release is supported.
