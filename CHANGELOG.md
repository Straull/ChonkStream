# Changes

## Not released yet

- **A program that writes the arguments of a tool call back in another way no longer makes the engine read the last answer again**: other white
  space, another order of the keys, `1.0` for `1`. The prompt cache on the disk compares them in the same way.
- The threads that route the rows of a long prompt live as long as the reading of it. They were started again for every micro-batch and
  MoE block. The tokens are the same. The gain on a real prompt was not measured.
- **Compact expert records without AVX-512**: the CPU kernel for processors that have only AVX2 now evaluates the records of the second expert
  file (`data\experts2.ncx`), with the same bits. On a Ryzen 5 5600X it takes 8 to 12 % less time per expert than with full records
  (synthetic records), and the same RAM holds about 6 % more experts. Generation was not measured, so the installer still leaves the file
  out on these processors; `install.ps1 -ExpertFile2 PATH` builds it.
- **A conversation whose last turns were changed is not read again from the start.** The server now keeps the states of up to 4 earlier turns
  beside that of the last one (`--restore-points N`, about 32 MB of RAM each). A request that edits an earlier question, drops turns or
  rewrites them, as some agents do, goes on from the latest kept state before the change. When that gives up more than half of a long
  conversation, the conversation is put aside first. Not yet tried with the model.
- The library of routings decides more clearly which recorded texts a conversation resembles. Estimated from the library itself, each text
  predicted from those on other subjects: with room for half of the experts, 9.3 instead of 10.0 % of the uses fall outside them; with
  room for a third, 23.2 instead of 26.6 %; with room for two thirds there is no difference. Speed was not measured. No token changes.
- On a processor with fast and slow cores the last tasks of a CPU expert call no longer wait for a slow core that is busy (`--pool-tail
  auto`), and a smaller `--threads` uses the fast cores first. Not tried on such a processor; nothing changes on the others.
- `bench/api_check.py` measures the speed of a running server and tests its endurance: streams, clients that hang up, requests side by
  side, edited conversations.

## 1.6.0 (25 December 2026)

Programs for calculation in the chat page, answers without a length limit, and the repairs found by a review of 1.5.0. The same request
gives the same tokens as 1.5.0, and the GPU kernels are the same. The benchmarks are new and measure real use.

### Before you update to 1.6.0

- **Search indexes are built again by themselves** at the first use, because words are now found that were missed before.
- Read library documents and snapshots again, as after every update: they fit only the build that wrote them.
- `nc serve` refuses `--lookup` and `--mtp-spec probe` on the command line: they did nothing there. From `nc.toml` they are left out with a
  warning.
- A preset that says 2,048 as its longest answer counts as "no limit set", also when you chose that number yourself in 1.5.0: set it again.
- **An answer in the chat page now ends only by itself or when the context is almost full**, not after 32,768 tokens. A model that repeats
  itself runs until you stop it. Other programs keep the limit of the server.

### New: Calculate with Python

- **"Calculate with Python"**, in the tools menu of the message box, off at first: the model may write small programs for calculation, counting,
  optimisation and simulation. They run in the sandbox without a network, at most 5 for one question, and can read your last message and the
  attached texts. Every program and its output stand under the answer. [How it works](docs/USAGE.md#calculate-with-python).
- **"Allow, and do not ask again in this chat"**: every program asks first; this answer lets the next ones of this one chat run without a
  question. A line shows it, with *Ask again*. It covers only these programs, only on this PC, and ends with the engine or when text from the
  web or from an MCP server enters the chat. With approved MCP tools it is not offered. [What it covers](docs/SECURITY-MODEL.md#programs-without-a-question-calculate-with-python).
- These programs normally start from a small copy of the installed Python (about 30 MB; the uninstaller removes it), so the sandbox does not
  open the whole installation for each run. Whether they make the answers of the model better was not measured.
- Stop, a reload or a closed tab ends a running program, also one of `run_powershell`. Python programs in tool calls are shown as code.
- API: `program` in `POST /api/tools/call`, the decision `allow_chat`, and `/api/tools/programs` ([API](docs/API.md#programs-of-the-chat-page)).

### New: the length of an answer

- Answers in the chat page have no length limit unless you choose one. After five minutes of thinking a line says how long it has been.
- With a chosen limit, a part of it is kept for the answer, so a long thought no longer uses up all of it. When the context is almost full,
  the page ends the thinking and has the answer written.

### Repaired: the server ended, or something was lost

- **With `--mtp-spec on`, the server could end with CUDA error 700** after graphics memory was given back (game mode, a long prompt).
- **With no experts in graphics memory (`--vram-gb 0`), the first longer prompt ended the server.**
- **A time limit on chats deleted library documents that other chats, even starred ones, still needed.** They stay now, and the preview
  names the documents that go.
- **A task of the agent was closed, and its work deleted at the next start, when another program held its files** while the server started.
- What you write to an agent task stays when old results are left out to save room.
- Changing a setting of the chat during a replay no longer cuts the saved chat.
- `update.ps1 -Rollback` keeps the remembered folders, so files that you moved after the update are found.
- A failed or interrupted rebuild of a search index keeps the index of before.
- Recorded runs: a write that failed no longer spoils the steps after it.

### Repaired: chat page

- Instructions and project can be set before the first message (`+`, *Project and instructions*), and a chat made from a summary shows it.
- After *New project* the next message goes into a new chat of that project; it went to the old chat.
- A question for a document waits for its turn, and stays when the reading fails. A tool call without a result is explained, with *Ask again*.
- The end of an answer no longer takes the keyboard from a button or from the library.
- The library and the first screen follow changes. Unsaved tool settings are not lost without a question. A file dropped where no chat is
  seen is refused with a sentence.
- Presets of 1.4.0 no longer bring the limit of 2,048 tokens back. Large WebP pictures with a transparent ground no longer turn black.

### Repaired: tools, jobs and search

- **Search indexes find words beside typographic marks, with accented capitals, in Chinese and Japanese, and in UTF-16 or Windows-1252
  files.**
- `web_fetch` dropped text with `background-color: transparent`, as pasted from an office program. Ordinary long addresses no longer ask
  again as if they held private data.
- Jobs failed for good on a broken character in a tool result.
- Cancelling a job, or stopping the server, ends a running script or a call to a local MCP server. A cancelled job stays cancelled. A call
  to an MCP server over HTTP still runs to its answer or its time limit, and `start.ps1` waits for it.
- `nc mcp`: *ask* and *summarize_file* give an answer with their default limits, and an error when there is none.

### Repaired: server and engine

- A long chat is read back from its file after Stop, in chats on a library document, and after a document was read.
- *Forget this* deletes the waiting file of the chat at once, also while another answer runs.
- Starting `nc serve` a second time on the same port no longer deletes the waiting conversation of the first one.
- Message numbers in errors and in `/v1/tokenize` fit the request when user messages follow each other.
- `--seed` keeps all 64 bits. `nc bench --replay` works with its default settings.

### Repaired: installation and scripts

- **`-RamGB 12,5` was read as 125.** With `start.bat` both spellings work now; anything else is refused with a sentence.
- Bug reports also replace folder names with an accent.
- `install.ps1`: a build of the faster files that could not begin stays asked for; a folder given as an expert file is refused before any
  download; naming a file that is complete no longer asks for the second one.
- Deleted expert files are no longer missed at each start, and `start.bat` does not offer the second one on a processor that cannot use it.
- The tray takes only `nc serve` for the server, not `nc mcp` or `nc run`.

### New: benchmarks of real use

- **The published figures now come from real tasks**: coding with its files, chats, a long manual, an agent with tools, contexts up to 512K
  tokens and answers of thousands of tokens, with default settings and without learnt statistics. Coding, with prompts of 10,099 to 13,017
  tokens of this project's source: 120.4 tokens/s over nine runs, all of it thinking, the first token after 6.7 s, 110.5 with this waiting.
  Behind 256K tokens 107.1. The first 225 to 253 tokens of a coding answer are slower: 75.6.
  [Everything measured](docs/PERFORMANCE.md#real-use-version-160).
- The four short prompts of the earlier versions give 122.18 tokens/s (1.5.0: 122.40).
- Anybody can repeat it: `bench\run_bench.ps1 -Profile real` ([how](bench/README.md#real-use)).
- `docs/PERFORMANCE.md` is shorter. The tables of 1.0 to 1.5 are in [docs/history](docs/history/PERFORMANCE-1.0-to-1.5.md).

## 1.5.0 (25 December 2026)

A new chat page, a smaller installation, fewer refusals for other chat programs, a little more speed, and a stop of the engine on long
prompts repaired. The same request with the same limit gives the same tokens as 1.4.0. At 20 GiB it writes 122.40 tokens/s (1.4.0:
118.24; [details](docs/PERFORMANCE.md#generation)).

### Before you update to 1.5.0

- **The chat page looks different, and most buttons have moved.** [Where things are now](docs/USAGE.md#new-page-where-things-are-now).
  Chats, projects, settings and files stay as they are.
- **Answers may be longer.** A request without `max_tokens` may now get up to 32,768 tokens, at most half of the context; it was 2,048.
  The chat page uses this limit too unless you set one (Settings > Answers > Longest answer); 2,048, which the old page wrote into
  every chat, counts as not set. A model that repeats itself runs longer before it stops. `--max-tokens 2048` brings the old limit back.
- **The installer no longer builds the two expert files by itself.** They make generation faster and take 96 GB: ask for them with
  `.\install.ps1 -FastFiles`. Files that you have stay in use, and a build that was interrupted goes on. An installation
  that has only the first file gets an offer for the second one instead of the file.
- **Read library documents and snapshots again**, as after every update: they fit only the build that wrote them. "Read again" in the
  library does it from the saved text.
- **A long conversation is written to the disk, in clear text, when an unrelated request needs the engine** (below). 1.4.0 did this for
  jobs only, and kept the file until the conversation went on or the server stopped; now it is deleted after 15 minutes.
  `--put-aside off` stops both.
- The GPU kernels are those of 1.4.0 and are not compiled again. Coming from 1.3.1 or older, read
  [the notes of 1.4.0](#before-you-update-to-140) too.

### Repaired

- **The engine could stop with `fatal: expert slab: slot ... out of range` on a long prompt**, when the pass took back VRAM from experts
  that were about to move in. Seen with a VRAM reserve of 5 GB; by the code possible with the default one too.
- The file of a conversation put aside for a job could lie on the disk for hours. It is deleted after 15 minutes.
- White space at the ends of an answer no longer forces a full read of the conversation.

### Chat page

- **The question is a heading, the answer plain text below it.** One message box holds attachments, thinking time, tools, whether
  anything can leave the PC, and what the engine does.
- **A tool asks for permission in that box**, not in a window. Deny comes first, and `Enter` in the message field never allows anything.
  A long command says that it goes on below.
- **Library and projects, Agent, Runs and Settings are pages.** Tools and MCP servers are part of the settings.
- **Agent mode:** Keep or Leave only chooses. One button then writes, with the names of the files above it.
- **Reading a long document:** a ruler, the time left, and a question that waits for the end of the reading.
- **Each answer has a record** with *Replay and compare*, and a strip that shows token by token which memory its experts came from.
  Recording it for every answer is off by default and makes writing about 10 % slower (one test).
- Checked mostly with a stand-in server, in Edge; [what was not tried](docs/CORRECTNESS.md#what-150-tested-only-lightly).

### Speed

- **Generation: 122.40 tokens/s** at `--ram-gb 20 --vram-reserve-mb 256` (1.4.0: 118.24), 128.21 with the speculative head
  (127.40), 121.39 at default settings (117.41; 4 runs). Three changes: the embedding rows of the first 32,768 tokens are in RAM
  from the first step on, the host moves experts beside the GPU's work and no longer before it, and promotions prefer the layers
  in which the GPU waits for the processor.
- The first of them helps the first use of a token in a process, so short runs gain the most ([what it does and
  costs](docs/PERFORMANCE.md#the-table-of-embedding-rows)). Its 170 MB come off the RAM arena; `--emb-cache 5120` brings the
  former state back.
- A prompt of 4,113 tokens is read as fast as before (3.60 s).

### Installation

- **Small start.** About 75 GB of free space is enough to begin, instead of 225. Without the two expert files the test PC gives 106.81
  tokens/s instead of 118.24 (1.4.0, 20 GiB of RAM for the experts). The plan names the free space each drive needs and what
  stays used ([how much, step by step](docs/INSTALL.md#how-much-disk-space)).
- An interrupted build of an expert file goes on without asking for its space a second time, and a file whose last check was cut is
  checked again. To give a build up, delete its file.
- The installer refuses the same name for both expert files.
- **`doctor.ps1` no longer refuses 12 GB cards.** Drivers report a little less than 12 GB, and the limit was 12.0. Such a card is not
  confirmed yet: it was only simulated on a 16 GB one ([what was tried](docs/TROUBLESHOOTING.md#other-hardware)).
- `fit.ps1` uses the speeds of 1.4.0, knows the context of a million tokens, and no longer says "measured" for a PC without AVX-512.

### Other programs

- **User messages in a row are joined**, as Mistral's own library does it. They were refused.
- **Effort names of other vendors** are accepted: `none` and `minimal` count as `low`, `medium` as `high`, `xhigh` as `max`. The recipe
  says which effort was used.
- **A side request no longer costs a long conversation.** Before a title, tags or another chat, a conversation of at least 4,096
  tokens goes to `<data>\runs\parked.ncsess`, and its next question reads it back instead of reading everything again. One
  conversation is kept. The file is deleted 15 minutes after it was written (`--put-aside-minutes N`, 0 = no limit), earlier when
  the conversation goes on, when the server stops, and by "forget this"; an incognito one is never written
  ([details](docs/API.md#a-conversation-put-aside)). Checked with 16K and 64K tokens, once each: the same tokens as without the
  interruption.
- `continue_final_message` means the same as `continue`.
- [CLIENTS.md](docs/CLIENTS.md) has settings for Open WebUI and OpenCode, from their documentation. The programs themselves were not tried.

## 1.4.0 (2026-12-24)

Faster, with the same tokens for the same text request, and about 65 corrections. Generation speed at `--ram-gb 20
--vram-reserve-mb 256`: 118.24 tokens/s (1.3.0: 105.36), 127.40 with the experimental speculative head (110.50).
**These speeds include the statistics that now come with the engine**; without them it is 117.55. Default settings
give 117.41 (105.11), 124.38 with the head (109.34); 17 GiB give 108.16 (96.38)
([PERFORMANCE.md](docs/PERFORMANCE.md#generation)).

### Before you update to 1.4.0

- **The first start compiles the GPU kernels again and is slower**, and so is its first long prompt.
- **Read library documents and snapshots again.** They fit only the build that wrote them. Expert files, settings, chats, the usage
  file and session files stay valid.
- **The release is 25 MB larger on the disk**: two data files lie beside `nc.exe` now (below).
- **Graphics cards older than the RTX 30 series** are refused by name, by the installer before the download and by the engine. They
  never worked: the kernels need compute capability 8.0.
- **For programs that use the API:** a conversation that ends with an answer needs `"continue": true` (400 otherwise; before, the
  answer was garbage). Projects, prompts and presets have a `rev`; a save made from an older one is refused with 409. Agent runs
  cannot be forked.
- Coming from 1.2 or older, read [the notes of 1.3.0](#before-you-update-to-130) too.

### Faster

No option is needed, and none of this changes a token.

- **Work queued ahead** (`--chain-gates`): in steps of one token the GPU work of up to four layers is queued before their experts
  are known, so the card waits less between them.
- **Experts read early**: idle processor threads read the experts that the next layer will probably need into their caches. Two
  guesses name them: one on the processor, from the guess map (`--warm-guess`), and a better one a little later, which the card
  computes beside the shared expert (`--late-lookahead`).
- **A library of routings, on by default** (`--topics auto`): the RAM keeps the experts that similar recorded texts used.
- **More experts in the same RAM** (`--ram-classes 16`): slots of up to 16 sizes, about 2 % more experts.
- **Fewer bytes per token**: the dense layers read each needed column of their weights once, also for two tokens
  (`--ffn-cols`), and a kernel of its own reads the next weights into the L2 cache of the card (`--gpu-reader`).
- **The speculative head** (`--mtp-spec on`, still experimental and off by default) reads only a quarter of the vocabulary for a
  guess, and the experts of both tokens are read early.
- **After a long prompt** every expert in VRAM is ready at once for the fast path.

### Long prompts

- **Long prompts are read 3 to 4 % faster**: first token after 16K tokens 8.21 s (1.3.0: 8.57), after 64K 31.84 s (33.01),
  after 1,045,097 tokens 521.4 s (538.6; one run each, 1.4.0 with 17 GiB for the experts, 1.3.0 with 20). After 4K tokens it
  takes 3.60 s, as before: there the SSD decides. The second matrices of the dense layers are no longer
  computed twice, the routed experts run on two streams (128 MB of VRAM during the pass), and the last layer computes only what is
  needed.
- After a prompt of 1,024 tokens or more the library of routings takes no part, because the prompt says more about the text.

### Two data files

Both are made from recordings of the official model at work, on prompts written for this project. They hold no weights and no text,
nothing of your chats is added to them, and the engine runs without them, a little slower.

- **`experts-topics.bin`** (2 MB), the library of routings: how often each expert was used in 143 recorded texts. `--topics off`
  turns it off; `nc topics` makes one of your own. On a subject that none of the texts resembles it can cost a little time.
- **`experts-guess.bin`** (23 MB, also in RAM), the guess map: fitted numbers that name the experts the next layer will probably
  use. `--warm-guess 0` turns it off.

The prompts and the programs that make them are in `tools\topics` and `tools\route_map`.

### Chats

- **Regenerate with a locked seed gives the same answer.**
- **After Stop, "Stop thinking" or Regenerate the conversation is not read again**, only what is new.
- **An old tab no longer overwrites newer texts** of a project or a prompt, and no longer removes files added elsewhere.
- **The browser asks before a typed message is lost.** What you type or attach while the page starts is kept. Tool results are
  saved one by one.
- **Copy and selection work while an answer is written**, the view follows only a reader who is at the end, and dialogs no longer
  close by accident or let Enter through to the page behind.
- **The import of a JSON export** keeps all branches, sources and Continue, and names what it left out.
- **A full context is named as such**, not as *Max tokens*. A file or book held by another program is "busy", not "gone".
- Print keeps long lines of code. Prompt names and variables may have any letters. Text can be dropped into fields.

### Server and API

- **Continuing an empty answer about a picture no longer ends the server for everybody.** An error while a request is read now
  gives 500 to that client alone.
- **Jobs and agent tasks wait when other programs hold the graphics memory**, and make the step again.
- A user message may follow the results of tools directly. A stop string that falls on a cut is recognised after `continue`.
- `stopped_by` can be `context`. A cancelled request is no longer sent again by the OpenAI libraries, and a body that is too large gets its
  413. [docs/API.md](docs/API.md) names the order of the messages and the default of `max_tokens` (2,048).
- **Python package**: calls that were cut get a result, any result of a tool is sent, and a lost connection is a `ChonkStreamError`.

### Tools and agent mode

- **A tool server (MCP) that hangs no longer blocks calls or the stop of the engine.** One that ends is started again, three times at
  most.
- **Files in Windows-1252 and UTF-16** are read and searched. The page warns before such a file is replaced, and a search names the
  files it left out.
- **Agent mode**: commands of several lines run to the end, and PowerShell with `>` or `|` works. Files that are not kept after a command
  are named, as are changed line ends. A cancelled task can go on, and a change refused as a conflict can be accepted once the file is
  back.
- Emoji and Persian words are no longer called hidden characters on approval cards. `web_fetch` knows all names of characters.

### Installing, updating, moving

- **`install.ps1` never deletes a model file or an `llvm-mingw` folder of yours**, and checks the ZIP, the drives and the space before the
  63 GB download.
- **An undone update (`-Rollback`) that was cut is announced** and has to be finished first; before, the next update could destroy the backup.
- `storage.ps1 -MoveData -IncludeModel` moves only the model, and a relative folder means the one you are in.
- `start.bat`: a wrong `-ExpertFile` no longer replaces the remembered one, `-Rebuild` rebuilds the notification-area icon, and an
  engine that is already running says which options it ignores.
- A second set of weights in the model folder is named by the installer and the doctor.

### Known limits

- **With the speculative head on, about 18 MB of VRAM stay in use after a long chat turn**, the room of 5 or 6 experts. Answers are not
  affected.
- **Right after an update** single tokens can stall for a moment while kernels are still compiled.
- "Copy as nc.exe command" is not offered for questions that Windows PowerShell would change; the page points to `--prompt-file`.
- Not measured: 21.5, 12 and 6 GiB, a fresh installation, the 128K and 256K prompts. Never tried: an old card, a
  published MCP server. [What was tested only lightly](docs/CORRECTNESS.md#what-140-tested-only-lightly).
- The limits of 1.3.1 below still apply.

## 1.3.1 (2026-12-23)

Corrections only. A text request gives the same tokens as in 1.3.0, and the published speeds are those of 1.3.0. Most of these
faults are in 1.2.1 too.

> **Do not run the `uninstall.ps1` of 1.3.0 or earlier.** It deletes the whole folder the ZIP was unpacked into, with your own
> files in it, and the whole toolchain folder. Update first, or take `uninstall.ps1` from the new ZIP: it works on its own.

### Nothing of yours is lost

- **`uninstall.ps1` and `tools\storage.ps1 -Reclaim` delete only files that ChonkStream put there**, and `uninstall.ps1` names
  what stays. A model whose download was not finished no longer goes with the group `Engine`.
- **A chat file that is damaged or held by another program** no longer costs the attachments of other chats. In a browser-only
  chat, deleting a fork no longer removes the files of the original, and a smaller copy of a picture no longer deletes the one
  just sent.
- **Long chats with the Uncertainty view are saved again.** After a few long answers the server refused them. Version 1.3.0
  cannot open a chat above its old limit of 200,000 values.
- **"Delete all of this" deletes only the chat it names.** A slow file goes to the chat it was chosen for, never into an
  incognito chat.
- **`usage.bin` and `tools.json`** are no longer replaced when another program holds them, and `install.ps1` keeps a file of
  another size in the model folder as `.old`.
- **An update that was cut** is announced and can be finished or undone (from 1.3.1 on). `storage.ps1 -MoveData` can be stopped.

### Chats and answers

- **A chat no longer gets stuck** with an error at every message after a stopped tool call, a deleted question or an import.
  Chats that were stuck work again. A tool call made after "Stop thinking" or Continue is run.
- **A game that takes the graphics memory no longer ends the server.** A long answer ends early with a message, and Continue
  goes on once there is room. The automatic game mode no longer stays on when the game ends during an answer.
- **Agent mode: Stop on a waiting plan can no longer lead to a permission without an approved plan**, and *Go on* works then.
- **What you approve is what is shown**: invisible characters, characters that reorder the text, bytes that are not UTF-8 and
  changed line ends are named. `web_fetch` also refuses the public addresses of this computer and its networks.
- **Files are read correctly**: euro signs and curly quotes in older text files, accents and all chapters of an `.epub`, times
  and phone numbers in Excel, the indentation of code from the web. Books added before must be added again.
- **Pictures** are turned upright as the camera recorded it, in the API and up to 1540 pixels in the page; their tokens change.
  A PNG with extra bytes behind its end is accepted.
- Uploads over a slow link are not cut after 60 s. The page says when a file can no longer be sent to the model.
- An answer cut at the beginning of a stop string can be continued exactly.

### Installing and starting

- **After an installation or an update, relative file names led into the kernel cache**: `--load-session work.ses` was not found.
- **Folders, model paths and file names with an accent** work, also in `install.ps1` and with `--prompt-file`.
- **Building** works from the repository ZIP and in a folder with a space. An installation from source now holds
  `nc-sandbox.exe`: without it, scripts, local MCP servers and agent programs were refused. Run `install.ps1` again to repair.
- **A page file that is off or too small**: the engine starts with fewer experts in RAM and says why.
- `start.bat -Rebuild` never goes on with the old engine, `start.ps1 -SelfTest` works with an API key, and the scripts work when
  they are started through PowerShell 7. `fit.ps1` shows its warning about low memory again.
- `--lookup` no longer stops with `--route-log` or the old schedules.

### API

- An empty assistant message in the history is accepted, except as the last one. 64-bit seeds can be replayed. A `dry_run` of the
  wrong type gives 400; before, the deletion was carried out.
- New answers: 413 `too_large` and 503 `file_busy` for a chat, 503 `context_vram_unavailable`, and
  `usage.engine.stopped_by: "vram"`.

### Still open

- Pictures in browser-only chats are not kept over a reload; the page says so before you send one.
- `web_fetch` cannot know the public IPv4 address of your router ([why it matters](docs/SECURITY-MODEL.md#web-pages-web_fetch)).
- Folders whose name has a square bracket are refused with a message when building or installing.
- Tested on one PC. Not tried: a real game that takes the memory, a PC without a page file, PowerShell 7 itself.

Read library documents and snapshots again: they fit only the build that wrote them. Everything else stays valid.

## 1.3.0 (2026-12-23)

Faster, with the same tokens for the same text request; an agent mode that works on a private copy of a folder; a chat
page that loses nothing; a lock for other computers. Generation speed at `--ram-gb 20 --vram-reserve-mb 256`:
105.36 tokens/s (1.2.0: 88.93); at default settings 105.11 (1.2.0: 87.72), with 24.4 GiB or more of RAM free at the start
([PERFORMANCE.md](docs/PERFORMANCE.md#generation)). [What was tested only
lightly](docs/CORRECTNESS.md#what-130-tested-only-lightly).

### Before you update to 1.3.0

- **If you start the server with `--allow-remote` and no key, add one.** It does not start without: a key needs at least 20
  characters, and `nc newkey` makes one ([how](docs/USAGE.md#use-the-engine-from-another-computer)). Other computers now
  get the model and nothing else; chats, tools and every other part each need an option of their own (`--remote-chats`,
  `--remote-tools` ...).
- **The first start compiles the GPU kernels again and is slower**, and so is its first long prompt: once seen, about 20 s
  instead of 14 until ready, and 19 s instead of 4 for a prompt of 4,000 tokens.
- **Read library documents and snapshots again.** They fit only the build that wrote them. "Read again" in the page does it
  from the saved text. Expert files, settings, chats, the usage file and session files stay valid.
- **Programs that call the routes of the chats** (`/api/projects`, `/api/conversations`, `/api/files`) now get 400 for a field
  of the wrong type. Before, it could end the server.
- **Requests that a proxy or a tunnel passes on for another computer are refused** by a server that was not opened.
- **With `--allow-remote` on a loopback address** (the way for a proxy or tunnel), your own browser counts as a visitor too:
  it sees the model, not your chats.
- **Defaults that changed**, none of which changes a token: `--ingest-threads` 3 (was 4), `--miss-split` 16 (was 12),
  `--emb-cache` 5120 (was 0), `--ingest-ahead` 0.6,8192,150,24,8192 (was 0.85,8192,0,0), the reader of the ingestion pass 16 x
  48 x 4 (was 8 x 24 x 8; the same memory), and the smaller readers of `--ingest-budget graded`. With a `--vram-reserve-mb`
  below 1024 the experts now fill the card up to 512 MB of physically free memory (`--vram-floor-mb 0`: as before).

### What you gain

- **Agent mode** ([how](docs/USAGE.md#agent-mode)): a goal, a folder and, if there is one, a test command. The model proposes a
  plan; once you allow it, it works alone on a private copy, runs the tests and repairs what fails. At the end you accept or
  refuse every change, and can undo it for 30 days. Programs run without network. It passed ten small trial tasks out of
  ten, one attempt each. [What it must not be used for](docs/USAGE.md#what-the-agent-mode-must-not-be-used-for).
- **Nothing gets lost.** Opening another chat no longer stops the answer. One message can wait its turn. Each chat keeps its
  unsent message and its settings. Two tabs can no longer overwrite each other's chat.
- **Backup and restore**: all chats, projects and attachments in one file, not encrypted. A restore only adds.
- **Word and Excel files as text**, shown before anything is attached. Files that cannot be read are refused with a reason.
- **Formulas are drawn as maths**, without a library. A click copies the source.
- **A lock for other computers**: a first lock over plain HTTP, not for the public internet
  ([what it protects](docs/SECURITY-MODEL.md#a-server-open-to-other-computers)).
- **French is complete**, numbers and dates included.

### Engine

- **Speculative head** (`--mtp-spec on`, **experimental, off by default**): the checkpoint's own prediction block guesses the
  token after the next one; a sure enough guess runs in the same step, and the normal sampler accepts or refuses it. Same
  tokens. With 20 GiB for the experts it gives 110.50 tokens/s instead of 105.36; with 17 GiB or less some texts get slower. It
  takes 586 MB of VRAM ([how](docs/USAGE.md#the-speculative-head)). Its settings: `--mtp-experts`, `--mtp-bits`,
  `--mtp-window`, `--mtp-gate`, `--mtp-sigma`, `--mtp-policy`, `--mtp-ahead`, `--mtp-fault`. Versions up to 1.2.1 refuse a
  session file saved with it.
- **One CUDA graph per block** (`--graphs`) and **the GPU experts beside the end of the mixer** (`--expert-tail`).
- **Fewer bytes per token**: the second matrix of the VRAM experts by columns (`--slab-cols`), the mixer matrices at 11.4
  bits per weight, lossless (`--mix11`), the first block's large product from a table (`--mix0-cache`).
- **More experts in memory**: the slab follows the VRAM that is physically free (`--vram-floor-mb`), experts that promotions
  push out of VRAM come back into RAM (`--read-back`), and idle CPU threads read ahead (`--warm`).
- **Faster first token**: the model files are read without the Windows file cache, a new reader and conversion, more
  read-ahead (`--ingest-ahead`), the kernels of the pass loaded beside the start.
- **Very long prompts**: position search on the tensor cores, faster attention and dense products, zero activations skipped.
  A prompt of 1,045,097 tokens was read in one go in 539 s with 20 GiB for the experts (1.2.0: 722 s with 20 GiB, in four
  processes).
- **Faster right after a long prompt**: the experts that make room for the pass are kept in RAM (`--ingest-retain`), and the
  VRAM is filled again in a shorter pause (`--ingest-refill-ssd`).
- **A library of routings** (`nc topics`, `--topics`, `--renew-prior`), off by default: the RAM keeps the experts that similar
  recorded texts used.
- `--miss-split-all`: several misses at once are read in pieces too. `nc abbench` takes prompts as token ids (`.ids`).

### Repaired

- **The search of the segment length before a long prompt could loop for ever** when the longest segment missed the free
  memory by less than 256 tokens. 1.2.0 and 1.2.1 have this fault.
- **The speed shown while an answer is written** is the one the engine measures. The page showed about a third of it.
- **The chat stays in place when an answer starts and ends**: the statistics strip keeps its height. The time the model
  thought stays above the finished answer, and the closed settings no longer leave a shadow at the right edge.
- **Older text files keep their accents** (Windows-1252, ISO 8859-15, Mac Roman, DOS 850), cells pasted from Excel are text,
  pictures show how long their encoding takes, and an `.epub` that unpacks to more than 64 MB is refused.
- **The search** ignores accents and finds words in any order. **The Tools button** stays when the tools are switched off.
  **The title of the tab** says what goes on. *Max tokens* says that it counts the reasoning.
- **A long prompt no longer looks like a dead connection**: a streamed answer sends its headers and a comment line, and `nc
  mcp` sends progress. The Python package keeps the conversation when `run_tools` fails.
- **Installer**: a log, downloads that go on after a cut, and the PC stays awake while it works.

### Known limits

- **Programs in the sandbox can read much of the Windows registry**, user variables set with `setx` included. This was so
  in 1.2.0 too; it is now documented and shown beside the permission.
- **A very long prompt leaves little RAM free**: 2.9 GB at the lowest while a million tokens were read with 20 GiB for the
  experts, on a PC with more than 24 GiB free at the start.
- An answer of the chat page needs its page: closing it stops the answer. *Max tokens* counts the reasoning, so a long thought
  can use up the answer.

## 1.2.1 (2026-12-22)

One correction. Nothing else in the engine changed, and the tokens are the same.

- **A long message after an answer could end the program**, with `fatal: Tiers::set_heat: inside a pending step` in the
  engine's log. The chat page then says "The engine does not answer", and the engine has to be started again. The page
  saves a message before it sends it, so chats kept on the disk are still there, but the engine has to read the
  conversation again.
  - **Who is affected:** 1.2.0 with less than 19 GiB of RAM for the experts (`--ram-gb` below 19, or no `--ram-gb` and
    less than about 22 GiB of RAM free at the start), when a message brings about 150 new tokens or more; and 1.2.0 with
    any amount of RAM when it brings 16,384 tokens or more. A new conversation in the same program is affected too.
    From the code, the first long message after a start can also meet it; this was not seen.
  - **When:** the last token computed before the message had all ten experts of the last expert block in VRAM. At
    `--ram-gb 17` this was so for 12 of 596 tokens looked at, about 1 in 50. Of 12 conversations whose first answer was
    cut at such a token, 7 ended the program; of 10 with other lengths, none did.
  - **1.1.0** has the same fault in its code, but only `--ingest-heat exact` or `mix` reaches it there; its default does
    not.
  - **If you stay on 1.2.0**, `--ingest-heat legacy` avoids it, with the same tokens.
- Snapshots saved in the library of the page fit only the build that wrote them: read those documents again after the
  update. Expert files, settings, chats and the compiled GPU kernels stay valid.
- Tests: a case for this fault in `t_tier` (V7); the relay test knows two addresses that the chat page of 1.2.0 added.

## 1.2.0 (2026-12-22)

Faster generation and much faster reading of very long prompts, with the same tokens for the same text request;
contexts up to 1,048,576 tokens; a new chat page with tools, images, documents and jobs; an API with tool calls.
Generation speed at `--ram-gb 20 --vram-reserve-mb 256`: 88.93 tokens/s (1.1.0 at the same setting: 79.60), four
prompts x 3 runs ([PERFORMANCE.md](docs/PERFORMANCE.md#generation)); at default settings 87.72 tokens/s, 8 runs (1.1.0:
78.50). The 80.65 tokens/s of the 1.1.0 entry below were measured at 21 GiB, which was not possible this time.

Much of what is new around the engine was tested once, on one PC. [What was tested only
lightly](docs/CORRECTNESS.md#what-120-tested-only-lightly).

### What you gain

- **Speed.** A [draft head](docs/HOW-IT-WORKS.md#the-draft-head) lets the engine go on before the exact output head
  has finished; weights are [read ahead](docs/HOW-IT-WORKS.md#weights-read-ahead-on-the-gpu) on the GPU; [better
  rules](docs/HOW-IT-WORKS.md#what-moves-between-the-tiers) decide which experts stay in memory.
- **Contexts up to 1,048,576 tokens** (`--ctx`; the default stays 262,144). Reading 1,045,097 tokens took
  12.0 minutes. The first token after a 64K prompt comes after 40.76 s (1.1.0: 51.77 s).
- **A new chat page**: conversations kept on the disk as a tree with edits and branches, projects, search, a context
  meter, a live view of the reasoning, presets, comparison of two answers, a recipe to repeat an answer exactly,
  folders and documents, English and French.
- **Images** as input, in the page and in the API.
- **Tools.** The model can read your folders, write files, fetch web pages, search a local index, and run PowerShell
  or Python scripts, each only if you turn it on. Programs run in a [sandbox](docs/SECURITY-MODEL.md) without network.
  Every web request goes through one checked exit. Risky calls ask you first.
- **MCP servers**, local or over HTTP, approved once and stopped when they change. `nc mcp` offers the local model to
  other MCP clients.
- **Jobs** that work without the page, survive a restart and wait for your permission. **Recorded runs** that can be
  replayed token by token or continued differently from any step.
- **Privacy controls**: incognito conversations, "Forget this" for everything made from a chat, and retention rules.
- **The API**: tool calls, stop strings, log probabilities, penalties and `logit_bias`, a thinking budget, `continue`,
  exact token counts, snapshots of a conversation, a prompt cache on the disk, progress of a long prompt, cancel,
  metrics ([API.md](docs/API.md)). A Python package is in `python\`.
- **Game mode** gives most of the VRAM back while you play.
- **Upkeep**: `update.ps1` with checksum and rollback, `uninstall.ps1`, a bug-report script that shows what it writes,
  a storage report, a hardware check, and an optional notification-area icon.

### Know this before you update

- **Chats are now stored on your disk**, in clear text, in `data\workspace` next to `nc.exe`. `--workspace-dir off`
  keeps them in the browser as before. The page imports the old chat once.
- **Requests that offer tools are recorded** by default, with everything the tools read (`data\runs`, 2 GB; `--record
  off`). A request log without any text is on too (`--request-log off`).
- **Text appears in groups of up to four tokens**, and the draft head takes about 165 MB of VRAM. `--draft-head off`
  returns to the head of 1.1.0.
- **`nc-sandbox.exe` must lie next to `nc.exe`**, or scripts and local MCP servers are refused.
- **The server opens its port before the model is ready.** `/health` then says `"status":"loading"` and `/v1/` routes
  answer 503. A script that waited for any answer must wait for `"status":"ok"`. The line `serve: http://...` still
  means ready.
- **Requests from web pages of other sites are refused** on every route, also from browser extensions that send an
  `Origin` header. Another host name needs `--allow-host`.
- **A page of your own** (`--page FILE`) needs a nonce on its script and style tags
  ([how](docs/SECURITY-MODEL.md#the-local-server)).
- `stop`, `logprobs`, `presence_penalty`, `frequency_penalty`, `logit_bias` and `tools` are now honoured; 1.1.0
  refused other values than the neutral ones. `/v1/models` and answers have new members (`system_fingerprint`,
  `recipe`). A tool call that the model writes without being offered tools is now reported.
- **The server can end with exit code 3** when the GPU is lost; `start.ps1` starts it again.
- **Defaults that changed**, none of which changes a token: `--promote-margin` 10 (was 3), `--ingest-heat auto` (was
  `legacy`), and the new `--evict-by use`, `--promote-stream on`, `--promote-tail on`, `--host-trim on`, `--gpu-ahead
  21`, `--ingest-park auto`, `--ingest-vacate drop`, `--ingest-refill after`. The last one makes a short pause (0.29
  to 0.42 s) after the second token that follows a long prompt; the first token comes earlier by more than that.
- **Generation right after a prompt of about 4,000 tokens is slower than in 1.1.0**: 58.90 against 67.32 tokens/s over
  the next 128 tokens (one run each). The whole request is still shorter, 7.8 s against 8.8 s.
- The expert files of 1.1.0 stay valid. Session files of 1.1.0 load. Snapshots of the server fit only the build that
  wrote them. The GPU kernels are compiled again at the first start.

### Engine

- **Draft head** (`--draft-head on|off`): a 1-bit copy of the output matrix proposes each token. The certified
  two-pass head checks four tokens at a time, mostly while the GPU would wait for the SSD, and every draw is repeated
  on its candidates before the token is shown. `--draft-fault` forces wrong proposals for tests.
- **Weights read ahead** into the GPU's L2 cache by small kernels that wait anyway (`--gpu-ahead`,
  `--gpu-ahead-mix-mb`, `--gpu-ahead-min-cpu`).
- **Placement**: the expert that leaves RAM is the one this conversation used least (`--evict-by`), promotions need a
  clearer advantage and are copied on a GPU stream of their own, and the heat after a long prompt weighs the whole
  prompt.
- **Less work on the engine thread** (`--host-trim`): vectorised routing keys and quantisation, with the same results.
- **Ingestion of long prompts**: the largest segment that fits, attention caches parked in RAM (`--ingest-park`), a
  fused exact search of the attended positions behind an integer pre-filter with a proved bound, a faster attention
  kernel, faster dense products in the same summation order, faster routing on the processor, and reads handed over by
  a thread of their own. No expert is moved before the pass, and the VRAM is filled again behind the first token. [Why each is exact](docs/HOW-IT-WORKS.md#very-long-prompts).
- **Lookup drafts** (`--lookup N`, off by default; `nc run` and `nc abbench`): tokens that followed an earlier
  occurrence of the recent text are computed in the same pass, with the same tokens as without. Useful when an answer
  copies its context ([how](docs/HOW-IT-WORKS.md#lookup-drafts)).
- **Vision encoder** for images, compiled and loaded only when an image arrives.
- **Options kept but off**, because they gave no measured gain: `--emb-cache`, `--ram-classes`, `--lookahead-wrap`,
  `--lookahead-skip`, `--lookahead-split`, `--miss-io`, `--pf-prio`, `--pool-tail`, `--l2-entry`, `--ffn1-w2pre`,
  `--expert-geo`, `--ingest-long-reserve-mb`.
- **Measurement**: `NC_KPROBE=1` times every GPU kernel; `nc abbench` prints what the slowest tokens have in common.

### Server and operation

- `nc.toml` with profiles, `nc config`, `nc --version`; `/health` with version, load progress, GPU status and
  features; `/metrics` for Prometheus.
- One check of address, origin, key and token before every route, made before the body is read.
- Windows is kept awake while a request is worked on.
- `POST /api/pdf/render` exists but answers 501: this build cannot render PDF pages.

### Build, tests and documents

- `build.ps1` also builds `nc-sandbox.exe` (with `nc`) and `nc_tray.exe`. New test programs cover the tools, the
  sandbox, the network exit, the page's stores, jobs and the server's access rules
  ([CORRECTNESS.md](docs/CORRECTNESS.md#test-programs)).
- Pull requests are checked by a CI job that builds the engine and runs the tests that need neither a GPU nor the
  model. [CONTRIBUTING.md](CONTRIBUTING.md) has the GPU and real-model checks and the exactness rule.
- New documents: [API.md](docs/API.md) and [SECURITY-MODEL.md](docs/SECURITY-MODEL.md). [USAGE.md](docs/USAGE.md) now
  describes every option.

## 1.1.0 (2026-12-21)

Faster generation, the same tokens: every change to the engine below gives logits byte-identical to those of 1.0.1
and the same generated tokens for the same prompt, options and seed. Generation speed at `--ram-gb 21
--vram-reserve-mb 256`: 80.65 tokens/s (1.0.1: 72.46), four prompts x 3 runs
([PERFORMANCE.md](docs/PERFORMANCE.md#generation)); at default settings 78.50 tokens/s (1.0.1: 71.39).

### Engine

- **Compact expert records in the RAM arena** (`--expfile2 auto|off|PATH`, default `auto`; environment variable
  `NC_EXPFILE2`). A second derived file, `data\experts2.ncx` (about 46.5 GB, built from `data\experts.ncx` by the
  new tool `xf_expfile2.exe`), stores every expert without its all-zero hidden units and with its scale bytes as
  small palettes. The RAM arena holds these records, so more experts fit in the same RAM and a miss reads fewer
  bytes; the CPU kernel evaluates them directly, with the same bits as the full records
  ([why](docs/HOW-IT-WORKS.md#compact-expert-records)). Used with the AVX-512 kernel, at least 3 CPU expert threads
  and `--rank-sum on`; a missing or refused file leaves the arena as in 1.0.1, in one line. Every record read is
  checked for structure; `--expfile2-verify` also checks its checksum, `--expfile2-spot N` sets the records checked
  at start-up. A read that fails falls back to the first file, then to the checkpoint. `--expfile v1` gives the
  1.0.1 arena exactly. Format: [EXPFILE.md](docs/EXPFILE.md#9-the-second-file-dataexperts2ncx-compact-records).
- **Doorbell with queue-ahead** (`--bell on|off`, default on). In a layer with CPU experts, the GPU work up to the
  next layer's shared expert is queued before the CPU experts finish, behind a gate kernel that the host opens with
  one store; the GPU no longer waits for a new submission. A gate waits at most `--bell-limit-us` (default 4000);
  then the queued work does nothing and is queued again, so a late CPU never changes a result
  ([details](docs/HOW-IT-WORKS.md#the-doorbell-with-queue-ahead)). Measurement options: `--bell-sleep-ns`,
  `--bell-submit one|two`, `--bell-blocks all|nomiss|miss`.
- **Two-pass output head** (`--head2 on|off`, default on with `--pack12 on`). The head is stored as two
  complementary planes in the same VRAM; a coarse pass over the first plane, with a proven error bound, selects every
  row the sampler can keep, and only those are computed exactly. Same candidates, same logits for the rows it
  returns, same tokens; commands that need whole rows run the full pass. `--head2-verify` checks every step against
  the full pass ([details](docs/HOW-IT-WORKS.md#the-two-pass-output-head)).
- **Dense feed-forward layers and shared experts in one launch each** (`--ffn1 on|off`, default on). The second
  matrix is stored by columns (same bytes) and the columns of hidden units that are exactly zero are not read;
  bit-identical results ([details](docs/HOW-IT-WORKS.md#dense-feed-forward-layers-in-one-launch)).
- **The engine's own kernel cache** (`--kernel-cache auto|driver|DIR`, default `auto`; environment variable
  `NC_KERNEL_CACHE`). The compiled GPU kernels are kept in `kernel-cache\` next to `nc.exe` (else
  `ChonkStream\kernel-cache` in the local application-data folder of the Windows account, at most 512 MB) instead of
  the driver's folder shared by every CUDA program, and their compile no longer depends on the folder `nc.exe` is
  started from (the run-time compiler now always runs from one fixed folder, so its cache entries are the same for
  every start). In 1.0.1 every first start from a new folder compiled the kernels again (6 to 7 s more on its first
  long prompt); in 1.1.0 they are compiled once after installation or an update (about 3 s more at start-up and about
  8.6 s more on the first 4,113-token prompt, measured at `--ram-gb 17`; a later start from another folder compiles
  nothing) ([details](docs/HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)).
- **Graded ingestion reader** (`--ingest-budget graded|fixed`, default graded). When the RAM available does not
  leave `--ingest-keep-gb` next to the default SSD reader of the layer-major pass, three smaller readers are tried
  before the prompt is fed token by token (about ten times slower). Same results; the run report records the reader
  used (`ingest.io_*`) ([details](docs/HOW-IT-WORKS.md#the-graded-ingestion-reader)).
- **Heat weighting after ingestion** (`--ingest-heat legacy|exact|mix`, default legacy; `--ingest-heat-alpha X`,
  default 0.75, mix only; `--heat-snapshot FILE`, a diagnostic). How the routing of a prompt ingested by the pass
  counts in the expert placement for the generation after it. The default is 1.0.1's rule; the generated tokens do
  not depend on the choice.
- **Early start of the CPU experts** (`--early-cpu on|off`, default on): in a layer with experts in RAM, the CPU
  threads start on them right after the routing, before the GPU experts are queued; identical results (no separate
  speed figure is published: the generation figures above include it). **Early flush** (`--early-flush on|off`,
  default off, superseded by the doorbell) is kept for comparison. `--gap-probe on|off` measures the GPU idle time
  around the kernels after the CPU experts.
- **`nc abbench`**: paired timing of several option sets on one loaded engine. The state of the tiers is saved after
  a warm-up and restored before every run, so each run replays the same conversation from the same state; runs
  disturbed by other processes are left out ([USAGE.md](docs/USAGE.md#other-commands)).
- The run report adds `effective.compact_arena`, `effective.expfile2_in_use`, `effective.kernel_cache_dir`, the
  two-pass head's state and the ingestion reader; `status` is `degraded` when a second expert file was found but is
  not in use.
- **`xf_expfile2.exe`** (`& .\build.ps1 xf_expfile2`; commands `build`, `verify`, `info`, `open`, `selftest`, `bench`,
  `sizes`, `poke`): builds, checks and describes the second expert file. `build` is resumable and works for a limited
  time per run (exit code 3: run it again). `verify` checks every record against the first file; on a processor
  without AVX-512 (or with `NC_CPU_KERNEL=avx2`) it skips only the comparison of the two fast CPU kernels, says so in
  one line and runs every other check. `selftest` needs no AVX-512 and no model
  ([EXPFILE.md](docs/EXPFILE.md#94-tool-xf_expfile2exe--buildps1-xf_expfile2)).
- **Tests.** New test programs `t_compact`, `t_cxadv`, `t_cxtier` (compact records), `t_belladv` (doorbell),
  `t_earlyadv` (early start of the CPU experts), `t_ffn1`, `t_ffn1adv` (single-launch feed-forward layers), `t_head2`,
  `t_h2adv` (two-pass output head), `t_ingadv` (heat weighting and graded reader), `t_tsnap`, `t_abadv` (the state
  snapshot behind `nc abbench`); `t_avx2` also covers the start / join of the CPU experts. `build.ps1 check` now also
  runs `t_avx2`, `t_compact --no-real`, `t_ffn1` and `t_head2` ([CORRECTNESS.md](docs/CORRECTNESS.md#test-programs)).

### CPU support

- **AVX2 fallback kernel and dynamic CPU dispatch.** A single `x86-64-v3` binary (the new default for `NC_MARCH`) now
  starts on any x86-64-v3 processor (AVX2, FMA, BMI2) and selects either the AVX-512 kernel (when CPUID and XCR0 report
  AVX-512 F, BW, VL, VBMI and VNNI) or a bit-exact AVX2 fallback kernel at start-up (`NC_CPU_KERNEL=avx2` forces the
  AVX2 path for testing and benchmarking). Measured on the development machine with the 1.0.1 engine (paired runs of
  the four reference conversations, identical generated ids): the default build is within the noise (-0.06 % at a
  17 GiB arena over 12 pairs, -0.06 % at 21 GiB over 8 pairs); with the AVX2 kernel forced, generation is 0.1 %
  (17 GiB) and 0.4 % (21 GiB) slower, the kernel alone about 1.9 times slower on one thread and 5 to 27 % slower on
  7 threads. No processor without AVX-512 has been tried. With the AVX2 kernel the RAM arena holds full records (the
  compact records need the AVX-512 kernel).
- **Separate AVX-512 translation units (`*_avx512.cpp`) and AVX2 units (`*_avx2.cpp`)** for the CPU expert kernel,
  record converter, `direct.cpp` and `sampler.cpp`. Setting `$env:NC_MARCH = 'znver5'` (or `'native'`) keeps the
  all-AVX-512 reference build unchanged.
- **Updated start-up check (`src/common/cpucheck.cpp`) and `doctor.ps1`** for x86-64-v3 baseline requirements and
  clearer diagnostics distinguishing unsupported CPUs from rebuildable target mismatches. The x86-64-v3 sets are
  required by every build, whatever `NC_MARCH` says (the AVX2 units are always compiled for them).
- **AVX2 test suite (`tests/t_avx2.cpp`) and kernel throughput benchmark (`tools/bench_kernel.cpp`)**: verifies
  bit-for-bit identity against `canon::eval_canonical` (and against AVX-512 when available) on synthetic Nano experts
  and adversarial inputs, tests `NC_CPU_KERNEL=avx2`, and measures experts/s at 1 and 7 threads.

### Installation and release

- **Single-command installer (`install.ps1`).** Chains hardware checks, resumable Hugging Face model download with
  pinned SHA-256 verification (revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`), NVIDIA NVRTC DLL extraction,
  optional engine build, optional resumable expert-file creation, and launching the chat page. Resumes cleanly where
  it stopped, prints every external URL/size/SHA-256 upfront, asks for confirmation before downloading anything, and
  supports `-DryRun` to inspect the full plan without downloading or writing anything.
- **The second expert file in the installer.** After the first expert file, `install.ps1` builds and verifies
  `data\experts2.ncx` (46.5 GB more, resumable); it skips it on a processor without AVX-512, where the engine does not
  use compact records. `-SkipExpertFile2` skips it (remembered; a later `-ExpertFile2` asks for it again),
  `-ExpertFile2 PATH` places it elsewhere, and `start.bat -ExpertFile2 PATH` passes it to the engine. `start.ps1`
  passes `--expfile2 auto` when it gives the engine the first file by its path, so an installed second file is used.
  Disk: about 225 GB free to start on one drive, about 160 GB used afterwards
  ([INSTALL.md](docs/INSTALL.md#what-you-need)).
- **No Python required for end users (`tools\get_nvrtc.ps1`).** Downloads NVIDIA's `nvidia-cuda-nvrtc-cu12==12.9.86`
  wheel directly in Windows PowerShell 5.1, verifies its pinned SHA-256, and extracts `nvrtc64_120_0.dll` and
  `nvrtc-builtins64_129.dll` via .NET `System.IO.Compression`. `tools\setup_toolchain.ps1` also verifies the pinned
  SHA-256 of `llvm-mingw-20261215-ucrt-x86_64.zip` and adds `-NoPython`.
- **Prebuilt Windows x64 release workflow (`.github/workflows/release.yml`).** Builds `dist\nc.exe`,
  `dist\xf_expfile.exe` and `dist\xf_expfile2.exe` for the default `x86-64-v3` target with `llvm-mingw`, so the
  prebuilt engine uses the runtime AVX-512 / AVX2 dispatch above (the workflow stops if `src\common\cpudispatch.cpp`
  is missing), runs CPU-only checks, and packages the release ZIP with all required third-party static-runtime
  notices (`LICENSE`, `NOTICE`, MinGW-w64 runtime, winpthreads, LLVM) while strictly excluding proprietary NVIDIA
  NVRTC DLLs and model weights.

### Documentation

- `docs/INSTALL.md` and `README.md` rewritten around the single-command installer; the manual six-step installation
  path remains available in full in the appendix of `docs/INSTALL.md`.
- `docs/HOW-IT-WORKS.md` explains each new mechanism; `docs/EXPFILE.md` describes the second file; every figure is
  labelled with the version that measured it, and the 1.0.1 figures are kept beside the 1.1.0 ones.

## 1.0.1

- **The fast ingestion pass now runs at default settings.** In 1.0 the layer-major pass required 2.5 GB of RAM to
  stay available after the host memory it plans (0.7 to 0.9 GB). The default RAM arena (available RAM minus
  `--reserve-gb`, 3 GiB) leaves about 3 GB available on a quiet 32 GB machine, so at default settings every prompt of
  150 tokens or more was fed token by token, about ten times slower (a 64K prompt: about 17 minutes instead of 52 s).
  The margin is now 1.5 GB. `--reserve-gb` stays 3, so generation speed at default settings does not change.
- **`--ingest-keep-gb X`**: the RAM, in GB, that must stay available while the pass runs (default 1.5, at least 0.5).
  Recorded as `config.ingest_keep_gb` in the run report.
- **A refused pass is visible.** When the pass is refused for lack of RAM, the engine prints one line starting with
  `warning:` that names the remedy (a smaller `--ram-gb`, closing programs, or a lower `--ingest-keep-gb`), also with
  `--quiet`. The server adds `ingest` (`pass`, `token_steps` or `not_run`) and, when refused, `ingest_note` to each
  answer's `usage.engine`.
- **Benchmark suite** (`bench\run_bench.ps1`): `-RamMarginGb X`, the RAM that must be free beyond the arena before a
  run (default 4.5, as before; at least 1.5), and `-EngineArgs '...'`, extra engine options added to every run. Both
  are recorded in `env.json` (`ram_margin_gb`, `engine_args`). `-RamGb default` measures the engine's own arena (no
  `--ram-gb`).
- **`start.ps1 -EngineArgs '...'`**: further engine options passed through, for example `'--vram-reserve-mb 256'`.
- **Charts** (`bench\plot.py`): a memory chart can hold several series (for example two VRAM reserves), with a
  legend and one marker shape per series; optional label placement, decimals and axis start.
- **Reference measurements at the maximum memory configuration** (`--ram-gb 21 --vram-reserve-mb 256`) and at
  default settings, replacing the 17 GiB arena of the first measurement run as the main setting of the documents.

## 1.0

First release.
