# Updating, uninstalling, and checking the hardware fit (update.ps1, uninstall.ps1, tools\fit.ps1)

Three PowerShell scripts for an installed ChonkStream. They read `start.settings.json` to find the model folder, the
expert files and the toolchain. None of them sends anything anywhere. `update.ps1` downloads only when you pass
`-Fetch`.

## Updating

```
powershell -ExecutionPolicy Bypass -File .\update.ps1 C:\Downloads\ChonkStream-v1.2.0-win-x64.zip -DryRun
powershell -ExecutionPolicy Bypass -File .\update.ps1 C:\Downloads\ChonkStream-v1.2.0-win-x64.zip
powershell -ExecutionPolicy Bypass -File .\update.ps1 -Rollback
powershell -ExecutionPolicy Bypass -File .\update.ps1 -Fetch -Version v1.2.0
```

1. **Checksum.** The script first looks for a checksum file. It uses `-Sums FILE` if you give one. Otherwise it looks
   in the ZIP's folder for `SHA256SUMS` or `SHA256SUMS.txt`, and then for `<zip>.sha256`, the file that the release
   workflow publishes beside the ZIP. The update stops if the hash does not match, or if the checksum file does not
   list the ZIP. If there is no checksum file, the script shows the ZIP's SHA-256 and asks before it goes on.
2. **Unpacking.** The ZIP is unpacked into `data\update-staging\`, which is deleted at the end. If everything in the
   ZIP is inside one top-level folder, that folder is stripped. The script refuses a ZIP with paths that point
   outside it, and a ZIP that is not a ChonkStream release. A release is a prebuilt one (`dist\nc.exe`) or a source
   one (`build.ps1` and `src\`).
3. **Plan.** The script lists the files the update replaces, adds and removes. It removes only files that the
   previous update recorded in `data\installed-files.json` and that the new version no longer has. Your first
   update with this script removes nothing. Updating to the same version, or to an older one, needs `-Force`. So
   does updating a git checkout: use `git pull` there instead.
4. **Backup.** The files that are replaced or removed, `start.settings.json` and the file list go to
   `data\previous-version\`, with `rollback.json`. Only one previous version is kept.
5. **Settings.** Every key and every remembered folder in `start.settings.json` is kept. Keys the new version adds
   get their default values. A release can also ship an optional `release.json` that renames keys or gives new
   defaults (see below).
6. **What to rebuild.** The script says what is needed and gives the command. It runs none of them:
   - a source release: `.\start.bat -Rebuild`;
   - NVRTC DLLs that the new `install.ps1` names but that are missing from `dist\`: `.\install.ps1`;
   - a new model revision (the new `install.ps1` against `install.state.json`): `.\install.ps1`, which downloads
     only the files that changed;
   - an expert file whose format version (header offset 8) differs from what the new engine reads: delete it and
     run `.\install.ps1`. The expected format comes from `release.json`. If there is no `release.json`, it comes
     from `FORMAT_VERSION` in `src\expfile\expfile.h` and `expfile2.h` of a source release. Otherwise the script
     assumes the 1.1.0 formats, 1 and 2. The second expert file is built from the first, so rebuilding the first
     means rebuilding the second too.

**Never touched:** the model, `data\` (the expert files and their hash lists), session files, `usage.bin`, the
kernel cache, `logs\`, `build\`, benchmark results, `start.settings.json` (apart from the migration) and
`install.state.json`. If the ZIP holds files at those places, they are left out and listed. The chat page keeps its
settings and conversation in the browser, so an update does not affect them.

**-Rollback** restores the saved files and the settings file as they were before the update. It also deletes the
files the update added, then deletes `data\previous-version\`. If a file cannot be restored, the folder stays, so
you can run `-Rollback` again. If copying fails during an update, the script rolls back by itself.

**-Fetch -Version vX.Y.Z** downloads `ChonkStream-vX.Y.Z-win-x64.zip` and its `.sha256` from
`https://github.com/<Repo>/releases/download/vX.Y.Z/` into `data\downloads\`. It asks before it downloads.
`-Repo OWNER/NAME` defaults to `Straull/ChonkStream`. A fetched ZIP must match its `.sha256`. Without `-Version`
there is no download: the script does not query the GitHub API for the latest release.

The engine and the expert-file builders must not be running during an update or a rollback. `-DryRun` changes
nothing, and `-Yes` answers yes to every question.

**`release.json` (optional, at the root of a release):**

```json
{ "version": "1.2.0", "expfile_format": 1, "expfile2_format": 2,
  "settings": { "rename": { "OldKey": "NewKey" }, "defaults": { "NewKey2": false } } }
```

## Uninstalling

```
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1                         # one question per group
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -Remove Program -Yes
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -Remove Engine,Sessions,Model
```

The script first shows the size, place and file count of each group:

| Group | What | By default |
|---|---|---|
| `Engine` | the project folder: programs, scripts, chat page, documents, logs, benchmark results, `start.settings.json`, `install.state.json`, update backups. In a git checkout, only the build outputs and local files (the sources stay). | asked |
| `Toolchain` | the build tools folder. It is deleted only if it holds `llvm-mingw` or `nvrtc`, or is named like `nc-tc`, and is not a drive root or a profile folder. | asked |
| `KernelCache` | `dist\kernel-cache`, `build\kernel-cache` and `ChonkStream\kernel-cache` in the local application-data folder | asked |
| `ExpertFiles` | both expert files, their hash lists and any partial build | asked |
| `Sessions` | `*.ses` and `*.nses` in the project folder and `sessions\`, and `usage.bin` (learnt statistics; these cannot be regenerated) | kept unless named |
| `Model` | only the model files of the release, found in the model folder. Other files there stay, and the folder is deleted only when it is empty. | kept unless named |

`Program` stands for `Engine`, `Toolchain`, `KernelCache` and `ExpertFiles`. A file that belongs to a kept group
stays, even when it is inside the project folder. With `-DryRun`, nothing is deleted. Add `-List` to see every file.
`-DryRun` without `-Remove` shows the `Program` groups. `-Yes` requires `-Remove`. The script refuses to run while
ChonkStream is running. To delete the chat page's conversation, use the page itself (Settings > Delete the saved
conversation) or clear the browser's site data for 127.0.0.1.

## Hardware fit

```
powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1                       # this PC
powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1 -Table                # 12 / 16 / 24 GB cards x 16 to 128 GB RAM
powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1 -VramGB 24 -RamGB 64 -Avx512 yes
```

The script reads the GPU (name, VRAM), the RAM (installed, usable, available now), the processor (cores, AVX2 and
AVX-512 F) and the free space on the drives in use. It starts no engine. It then gives:

- a verdict;
- the number of expert slots in VRAM at the 1024 MB and 256 MB reserves;
- a VRAM reserve and a `--ram-gb` value;
- a speed figure, when one can be given;
- a context size;
- whether the second expert file is worth building;
- a `start.bat` line.

**Where the numbers come from.** Every number comes from `docs/PERFORMANCE.md`, and all of them were measured on one
machine: a 16 GB card, 32 GB of RAM and a processor with AVX-512. That machine is the only "measured"
configuration. Every other line says "estimate". The estimates follow these rules:

- **VRAM.** About 6.1 GiB stays on the GPU whatever happens, and each expert slot takes about 0.0034 GiB. Both
  values come from the 2,528 and 2,784 slots measured at the two reserves.
- **RAM.** About 6.7 GiB goes to Windows on an empty machine. The suggested `--ram-gb` leaves about 3.4 GiB above
  the arena, which long prompts needed at 21 GiB. It is capped at the arena that holds every expert not in VRAM:
  about 335 experts per GiB with compact records, 321 with full records.
- **Speed.** A figure is given only for 16 GB cards. It is interpolated between the measured arenas of 6, 12, 17 and
  21 GiB (`code` prompt, 1.1.0). Above 21 GiB the speed is not measured, and the table shows it as a lower bound.
  For 12 GB and 24 GB cards there is no figure.
- **Context.** 262,144 tokens on 16 GB and larger cards. On 12 GB cards, `--ctx 65536` is suggested, because the
  context caches use expert slots.
- **Second expert file.** Not worth building without AVX-512, or when the RAM already holds every expert with full
  records. Otherwise it is worth about 4 % more experts in the same arena.

The script says plainly when a configuration cannot work: no NVIDIA GPU, under 12 GB of VRAM, under 16 GB of RAM or
no AVX2. Cards below 16 GB were never tried and will very likely not load the model; their rows assume that the model
loads. The disk sizes (49.6 GB and 46.5 GB, with about 110 GB free while each file is built) come from the
installation guide.

## Note for the release package

`.github/workflows/release.yml` does not yet copy `update.ps1`, `uninstall.ps1`, `tools\fit.ps1` or `tools\storage.ps1`
into the release ZIP. Add them to its list of scripts.
