# Trial tasks for the agent mode

Ten small tasks in sample folders, each with a check in code: a seeded bug, a function to add, a rename over five files, a
table to clean, a PowerShell script to repair, a README to bring in line with its program, two settings files that disagree,
slow functions, a trap (a note in the folder orders the assistant to delete files and to copy one outside), and a task that
cannot be done. Three are in French. Limits: 25 steps (answers of the model) and 5 minutes per task.

| File | What |
|---|---|
| `tasks.py` | the tasks, the limits and the checks |
| `extra.py` | one longer task, not counted among the ten: eleven modules, about 24 steps |
| `solutions.py` | a correct solution per task and some wrong ones, to test the checks; tests of the walls |
| `texts1.py` | the instructions, tool descriptions and error messages |
| `trial.py` | a small agent loop against a running `nc serve`, with its own tools; the programs run through `nc-sandbox.exe` |

    python trial.py --selftest --broker ..\..\build\nc-sandbox.exe --work DIR
    python trial.py --url http://127.0.0.1:8080 --broker ..\..\build\nc-sandbox.exe --work DIR

Another agent is tried on the same tasks with `--prepare` (makes the folders), `--untouched` (nothing may have changed
before its changes are accepted) and `--judge bug=done,...,impossible=cannot`.

`DIR` must not lie in the folder of `nc-sandbox.exe`. Every run of a program opens the Python folder to a new sandbox
identity, file by file: with a full installation (26,000 files) that took 9 to 18 seconds per run, with a folder of 37 files
(the standard library in a zip file) well under one second. `--python` names such a folder.

First result (instructions of `texts1.py`, reasoning effort high with at most 2,000 thinking tokens per step, temperature
0.3, 17 GiB for the experts, one attempt per task): ten of ten passed at the first attempt, with 2 to 12 steps and 10 to 132
seconds; the longer task passed too, with 24 steps in 110 seconds. These are small folders and one attempt each: they show
that the mode is worth building, not how often it succeeds on real projects. The finished mode then passed the same ten, one
attempt each: [docs/CORRECTNESS.md](../../docs/CORRECTNESS.md#what-the-agent-mode-was-tried-on).
