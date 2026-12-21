## What this changes

<!-- One subject per pull request. What, and why. -->

## Does this change any generated token?

- [ ] No: it does not touch the path that computes or samples tokens (kernels, sums, rounding, sampler, tokenizer,
      chat template, option defaults).
- [ ] It touches that path, and the tokens of the default options are unchanged: I compared 500 generated tokens of a
      code prompt and a maths prompt (fixed seed) before and after, on the real model. Ids or hashes:
- [ ] It touches that path and I could not run the real model (a maintainer will run the reference check).
- [ ] New behaviour that changes tokens is behind an explicit opt-in option (default off), and docs/CORRECTNESS.md
      describes it.

## How I checked it

<!-- Build, which tests (CPU-only tests run in CI; GPU and real-model tests do not), what you ran yourself. -->

## Checklist

- [ ] New or changed options are described in docs/USAGE.md (CI checks this against `nc help`).
- [ ] Nothing is sent over the network; servers still bind to 127.0.0.1 by default.
- [ ] If AI tools helped: I have read, built and tested the change myself.
