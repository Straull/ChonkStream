# Build changes from the first assembly of the 1.2 lanes

- `build.ps1 all` now also builds `build\nc-sandbox.exe` (the tool sandbox broker, which must ship next to `nc.exe`)
  and `build\sb-probe.exe` (the helper that `t_sandbox` runs inside the sandbox). `build.ps1 nc-sandbox sb-probe
  t_sandbox` builds just those three. `tools\sandbox\build_sandbox.ps1` still works but is no longer needed.
- `nc.exe` links the network exit (`src\net\egress.cpp`, `egress_text.cpp`, `egress_cli.cpp`). Nothing in the engine
  calls it yet; the web tools will use it.
- `build.ps1 check` also runs `t_caps_tools`, `t_caps_mcp`, `t_caps_retrieval` (each in a scratch folder under
  `build\check`) and `t_egress`. `t_sandbox` is not in the check: it creates and removes sandbox profiles on the
  machine and needs `nc-sandbox.exe` and `sb-probe.exe`. Run it by hand: `build\t_sandbox.exe <scratch folder>
  [--no-public]`.
