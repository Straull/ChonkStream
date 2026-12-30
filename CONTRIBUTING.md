# Contributing to ChonkStream

Thank you for helping. ChonkStream is a small project with one promise above all others: **with the default options
the engine generates exactly the tokens it generated before**. Most of this page is about keeping that promise.

## Building

You need Windows 10/11 x64 and PowerShell. Nothing is installed system-wide.

```powershell
# once: the toolchain (llvm-mingw, NVRTC and a Python venv with numpy) in a folder with a SHORT path
powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 -Dir C:\nc-tc

# every new PowerShell window
Set-ExecutionPolicy -Scope Process Bypass
$env:NC_TC = 'C:\nc-tc'
. .\env.ps1

& .\build.ps1 nc                 # build\nc.exe
& .\build.ps1 nc t_tok t_server  # the named programs
& .\build.ps1 list               # every target
& .\build.ps1 check              # builds and runs every test that needs neither the model nor a generated file
```

`build.ps1` compiles each source once into `build\obj` and only recompiles what changed. `-Jobs N` sets how many
compilations run at the same time (default 2). The default target is x86-64-v3 (AVX2) with AVX-512 chosen at run time;
`$env:NC_MARCH = 'znver5'` or `'native'` before `. .\env.ps1` gives a host-tuned build.

## Tests

Every test program in `tests\` ends with a pass line (`ALL: PASS` or a count of failed checks that must be 0) and exit
code 0. [docs/CORRECTNESS.md](docs/CORRECTNESS.md#test-programs) has the full table. In short:

| Needs | Tests | Run by CI |
|---|---|---|
| Nothing but the toolchain (CPU only) | `t_tok`, `t_npzw` (+ `tests\t_npzw.py`), `t_server`, `t_remote`, `t_vision`, `t_workspace`, `t_load --no-real`, `t_placement`, `t_pfpool`, `t_avx2`, `t_compact --no-real`, `t_cpucheck`, `xf_expfile2 selftest`, `python ref\ncref.py --selftest`, `tests\test_relay.py` against `tests\mock_engine.py`, `python tests\test_page_untrusted.py`, `test_page_details.py`, `test_page_ask.py`, `test_page_read.py` and `test_page_programs.py` (they need Edge or Chrome), `t_programs --no-sandbox`, `python tests\test_install.py`, `python tests\test_scripts.py`, the tests of `python\` | yes |
| Nothing but the toolchain, on your own PC | `t_context`, `t_ops_config`, `t_ops_power`, `t_ops_game`, `t_caps_tools`, `t_caps_mcp`, `t_caps_retrieval`, `t_sec`, `t_egress`, `t_runs`, `t_programs`, `t_topics`, `t_guess`, `t_agent` (all in `build.ps1 check`), `t_sandbox <scratch folder>`, `python tests\test_page_chats.py`, `test_page_office.py`, `test_page_maths.py`, `test_page_lock.py`, `test_page_agent.py` (Edge or Chrome) | no |
| An NVIDIA GPU, no model | `t_base`, `t_stream`, `t_attnb`, `t_attn`, `t_gdp`, `t_gemm`, `t_ffn1`, `t_head2`, `t_mix11`, `t_graph`, `t_vram`, `t_pair`, `t_mtpd`, `t_engine` (tiny synthetic checkpoints against the numpy reference), `t_session`, `t_belladv`, `t_earlyadv` | no: run them yourself |
| The real model and / or the expert files | `t_load` (all parts), `t_canon`, `t_tier`, `t_expfile`, `t_cxadv`, ... | no: run them yourself |
| Generated inputs (`tests\make_inputs.ps1`) | `t_prefill`, `t_ingest`, `t_mtp`, `t_kvadv`, ... | no |

Run GPU tests one at a time: two of them at once can exhaust the VRAM of a card that also drives the display.

### Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main`, on GitHub-hosted Windows runners only.
It has no GPU and no model weights, so it covers the first row of the table above, plus:

- every `*.ps1` file must parse and every `*.py` file must compile;
- every option printed by `nc help` must be described in [docs/USAGE.md](docs/USAGE.md). If you add an option,
  document it. (`.github/undocumented-options.txt` can list exceptions; it is empty and should stay so.)

To work on the chat page without the model, run `python web/dev/mock_server.py --port 8090`: it serves the page and
imitates the server. Words such as `!error`, `!cut`, `!think` or `!tool` in a message start the matching cases; the
head of the file lists them. A route added to the server needs a line in the table of `src/server/guard.cpp`, and a
part that stores something made from a conversation must register itself in `src/server/privacy.h`, so that "forget
this" finds it.

A green CI run says nothing about the GPU path or about generated tokens. That part is on you, as below.

## The exactness rule

A change to anything that computes or samples tokens (kernels, the order of a sum, a rounding, the sampler, the
tokenizer, the chat template, the default of an option) must:

1. leave the tokens of the default options unchanged. Check it on the real model: generate 500 tokens of a fixed
   prompt with a fixed seed (`nc run ... --seed N --effort high`) before and after your change and compare the token
   ids (or their hash) - they must be identical. Do this for at least one code prompt and one maths prompt.
2. put any NEW behaviour that changes tokens behind an explicit, opt-in option (default off).
3. be described in [docs/CORRECTNESS.md](docs/CORRECTNESS.md): what changes, why the result is still correct, how it
   was checked (against `ref\ncref.py`, a test program, or both).

Pull requests that change generated tokens by default are not merged, however good the speed-up. If you cannot run the
real model, say so in the pull request: a maintainer will run the reference check, and it may take a while.

## Reporting a divergence

A divergence is the engine producing different tokens than it should: different tokens for the same binary, prompt,
options and seed (between runs, memory settings, placements or versions), or a clear disagreement with the numpy
reference `ref\ncref.py`. Use the **Divergence report** issue form and include:

- the exact command line (all options, the seed) and the prompt file, or the token ids;
- the version: the name of the release zip, or the commit of your own build (`git rev-parse HEAD`) and its `NC_MARCH`;
- the first position where the token ids differ, and the two id sequences;
- the report of `tools\bugreport.ps1 -Zip` (build, processor, GPU, driver, RAM, last status lines; it sends nothing).

## Pull requests

- Keep a pull request to one subject. Describe what it changes and how you checked it.
- Code comments and documents are in English.
- Everything stays local: no telemetry, no network access the user did not ask for, servers bind to 127.0.0.1 by
  default. Pull requests that add a third-party library need a very good reason; a small own implementation is
  preferred.
- The pull-request template asks whether your change alters any generated token. Answer it honestly.

## A note on AI assistance

ChonkStream is written with the help of AI coding assistants. Contributions made with such tools are welcome on the
same terms as any other: you are the author, you have read the change, built it and tested it, and you can explain
it. Please say in the pull request which checks you ran yourself.

## Licence

By contributing you agree that your contribution is released under the project's licence (see [LICENSE](LICENSE)).
