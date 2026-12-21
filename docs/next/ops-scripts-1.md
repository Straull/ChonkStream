# Bug reports and disk management (tools\bugreport.ps1, tools\storage.ps1)

Two PowerShell tools for an installed ChonkStream. Both read `start.settings.json` (written by `start.ps1`) to find the
model folder, the expert files and the toolchain, and accept `-ModelDir`, `-ExpertFile`, `-ExpertFile2` and
`-ToolchainDir` like `doctor.ps1`. Neither downloads anything or sends anything anywhere.

## Bug report

```
powershell -ExecutionPolicy Bypass -File .\tools\bugreport.ps1          # or: .\doctor.ps1 -Report
powershell -ExecutionPolicy Bypass -File .\tools\bugreport.ps1 -Zip     # one .zip instead of a folder
```

The script first shows every file it would write, in full, then asks `Write them? [y/N]`. Only after a yes does it
write `bugreport-<date>-<time>\` (or `.zip`) next to `start.ps1`. `-Yes` skips the question (scripts), `-OutDir DIR`
chooses the place, `-LogLines N` the number of log lines kept (200), `-NoDoctor` leaves out the doctor run.

| File | Contents |
|---|---|
| `versions.txt` | engine identity line (`nc help`) and the CPU kernel it selects, `nc.exe` size, date and SHA-256, source commit for a git checkout, Windows edition and build, GPU, driver, VRAM, PCIe link, CPU and its AVX2 / AVX-512 flags, RAM, the drives in use |
| `doctor.txt` | the full output of `doctor.ps1` |
| `logs.txt` | the last status lines of `logs\engine.log`, `logs\relay.log` and their `.prev.log` copies |
| `settings.txt` | the five keys of `start.settings.json`, the revision in `install.state.json`, which ChonkStream environment variables are set (not their values) |
| `files.txt` | model file sizes against the release, the header fields of both expert files, the results of their hash lists |

Redaction works by allow-list. From the logs, the script keeps only lines that start with one of the engine's own
status words (`engine:`, `tiers:`, `serve:`, `session:`, `warning:`, `fatal:`, ...). Every other line is dropped,
and the report gives the number of dropped lines. Prompts, answers and conversation text therefore never reach the
report. Session files, `usage.bin` and environment values are never read. In every copied line:
- the project, model, data and toolchain folders become `<root>`, `<model>`, `<data>` and `<toolchain>`, and
  any account folder becomes `<home>`;
- the account and PC names become `<name>`;
- e-mail addresses, IP addresses other than 127.0.0.1 and URL query strings are replaced;
- anything that looks like an API key, a token or a password becomes `<redacted>`.

Read the files before you share them.

## Storage

```
powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1                        # report, changes nothing
powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1 -Verify                # integrity check
powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1 -Reclaim Safe -WhatIf  # what would be deleted
powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1 -MoveData -Destination D:\nc-data -WhatIf
```

**Report.** For each item (model, expert files, kernel cache, logs, benchmark results, engine build, `dist\`,
toolchain, usage statistics, session files in the project folder), the report gives its size and place, whether it
can be regenerated, and how. It also gives the free space on each drive in use.

**-Verify.** Computes the SHA-256 of the model shards and of the two expert files. The process runs in Windows
background mode, with low CPU, disk and memory priority.
- **Resumable.** Ctrl+C stops the check. The same command continues where it stopped: by shard for the model, by
  1 GiB block for the expert files. `-Restart` starts a new pass. `-Only Model|Experts` limits the check.
- **Model shards.** A shard of the released size is compared with the digest pinned in `install.ps1`.
- **Expert files.** They are built on this PC, so they have no published digest. The first complete check records a
  baseline, and every later check compares the file with it. A mismatch names the 1 GiB block and its byte range.
  A rebuilt file (new size or date) starts a new baseline, and so does `-Rebaseline`.
- **Hash lists.** `data\model.sha256.json` holds the model's list, so nothing is written into the model folder.
  Each expert file has its list beside it, in `<file>.sha256.json`.
- **Exit code.** 1 if any file differs.

**-Reclaim** deletes regenerable items. Give the item names, separated by commas:

| Item | What is deleted | How it comes back |
|---|---|---|
| `KernelCache` | `dist\kernel-cache`, `build\kernel-cache` and `ChonkStream\kernel-cache` in the local application-data folder | compiled again at the next start |
| `Logs` | `logs\` | written again at the next start |
| `BenchResults` | `bench\results`, `bench\fidelity\results` | written again by the next benchmark |
| `Build` | `build\obj`, `build\*.exe` | `start.ps1 -Rebuild` (about 30 s); refused without `dist\nc.exe` or a toolchain |
| `ExpertFile2`, `ExpertFile` | an expert file and its hash list | `install.ps1` builds it again (several minutes, write-bound) |
| `Toolchain` | the toolchain folder | `install.ps1`; refused when there is no `dist\nc.exe` |

`Safe` stands for `KernelCache`, `Logs` and `BenchResults`. The model, `usage.bin`, session files and the remembered
settings are never deleted.

**-MoveData -Destination DIR** moves the expert files and their hash lists to DIR. With `-IncludeModel`, the model
files go to `DIR\model`. On the same drive, each file is renamed in place. To another drive (or with `-Copy`), each
file is copied to `<name>.part`. The copy is checked: its length, its first 4 KB and 32 sampled 1 MiB blocks. The
check keeps the file's date, so the hash lists stay valid. The copy is then renamed, and only after that is the
original deleted. A copy that fails the check is deleted, and the original stays. Before anything moves, the script
checks the free space (with a 1 GB margin) and makes sure nothing already exists at the destination. At the end, it
updates `start.settings.json`: only the moved paths change, and the other keys stay as they were. The emptied model
folder stays, and you can delete it yourself.

Every deletion and every move asks first (Y / A / N / L). `-WhatIf` shows what would happen and does nothing. `-Yes`
answers yes to every question (`-Confirm:$false` does not pass through `powershell -File`). `-Reclaim` and
`-MoveData` refuse to run while `nc.exe` is running.
