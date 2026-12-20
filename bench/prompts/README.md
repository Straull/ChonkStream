# Benchmark prompts

Every prompt in this folder was written for this repository's benchmark suite. They are original texts, not taken
from any dataset or third-party benchmark, and they are distributed under the repository's licence (MIT, see
`LICENSE` at the root of the repository).

**Standard prompts** (set `standard`): the prompts of the generation, memory, determinism and session scenarios, and
the only prompts the coldwarm scenario uses to teach its warm usage statistics.

| Id | File | Domain | Task | Seed | Effort |
|---|---|---|---|---|---|
| `code` | `code.txt` | code | write a short Python function with tests | 1101 | high |
| `fr` | `fr.txt` | French | explanation in French, four short paragraphs | 2203 | high |
| `story` | `story.txt` | creative writing | short story, about 300 words | 3307 | low |
| `math` | `math.txt` | mathematics | step-by-step arithmetic with a check (answer: 3 pm) | 4409 | high |
| `chat` | `chat.json` | conversation | a multi-turn conversation (three user turns, two assistant turns) about a balcony vegetable garden; the model answers the last user turn | 4511 | low |

**Held-out prompts** (set `heldout`): ten prompts that no usage statistics of the project have ever seen and that
the suite never uses to teach statistics. They measure how well the expert placement carries over to new text.

| Id | File | Domain | Task | Seed | Effort |
|---|---|---|---|---|---|
| `h_js` | `h_js.txt` | code | JavaScript duration parser with error cases and asserts | 6101 | high |
| `h_c` | `h_c.txt` | code | in-place run-length squeeze of a C string, with a test `main` | 6203 | high |
| `h_math` | `h_math.txt` | mathematics | open box of largest volume from a 30 x 20 cm sheet, with a derivative | 6307 | high |
| `h_science` | `h_science.txt` | science explanation | why a heat pump gives more heat than the electricity it uses | 6409 | high |
| `h_chat` | `h_chat.txt` | conversation | casual message asking for a day plan with a visiting brother | 6511 | low |
| `h_fr` | `h_fr.txt` | French | message to the residents of a building about the bicycle room | 6613 | low |
| `h_summary` | `h_summary.txt` | summarisation | summary and title of a short report on a ferry trial (the report is part of the prompt) | 6719 | low |
| `h_json` | `h_json.txt` | structured output | a rowing club's equipment as JSON following a given shape | 6823 | low |
| `h_poem` | `h_poem.txt` | creative writing | four-stanza poem spoken by the first tram of the morning | 6929 | low |
| `h_advice` | `h_advice.txt` | practical advice | prioritised kitchen shopping list for a first flat on a budget | 7031 | high |

`prompts.json` is the list the suite reads: file, sampler seed, reasoning effort, set and domain of each prompt.
The text files are UTF-8 without a byte-order mark; each one is sent as a single user message, without a system
prompt. `chat.json` (type `conversation`) is a list of messages; `../chatids.py` turns it into token ids in the
engine's chat format, which the suite gives to `nc run --ids-file`.

To add a prompt: write it in a new `.txt` file and add an entry to `prompts.json` with a new id, seed, set and
domain. A held-out prompt must stay out of every usage file you build, or it is no longer held out. Results
obtained with different prompt files are not comparable: the summary records the SHA-256 of every prompt file it
used, so that a changed prompt is visible.

The long prompts of the context and shapes scenarios are not stored here: they are assembled at run time from the
repository's own source files by `../longctx.py` (see `../README.md`, "Long prompts and conversation prompts").
