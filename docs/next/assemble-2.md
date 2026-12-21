# Changes made while joining the API, long-context and security parts

- `nc serve` answers `/health` from its first second. `start.ps1` and the tray icon now wait for `"status":"ok"` instead of
  any answer, so "Ready" still means that the model is loaded. Starting `start.ps1` a second time while the first one is
  loading opens the page, which shows the load.
- Game mode works in `nc serve` (the Engine panel of the page, `POST /api/admin/vram`, `--game-mode auto`): the switch
  existed but was never connected to the server.
- A chat started on a snapshot of a conversation goes on after the last answer of that conversation. The first version left
  the answer out, and the server refused the request (`session_mismatch`). When the saved conversation had tools, its tool
  list is sent again, because it is part of the saved state, with `tool_choice: "none"`.
- Every request that changes something under `/api/` is refused (403) when the browser says that it comes from another web
  site. This now includes the tools, the approvals, the MCP servers, the prompt library and the local search indexes.
- The option sets and the help text of `nc` hold every 1.2 option; `--tools` and `--mcp` accept only `on` or `off`.
- The calculator tool says so when a large whole number was rounded to 15 digits. The MCP review button of the page is
  named "MCP: review", and sizes above 1 GB are shown in GB.
