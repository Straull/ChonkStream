# 07 — Tekken tokenizer (tekken.json, tokenizer version v15) and chat template

Scope: TEXT-only. Turning a chat into the token-id sequence the model is prefilled with, and turning
generated ids back into reasoning / content / tool calls. Vision tokens are only named.

Sources (repo-relative; `A/` = `vllm-fork/`, `B/` = `llama.cpp/`):

| what | where |
|---|---|
| A tokenizer glue (Python) | `A/vllm/tokenizers/mistral.py`, `A/vllm/renderers/mistral.py` |
| A tokenizer glue (Rust) | `A/rust/src/tokenizer/src/tekken.rs` |
| A output parser | `A/vllm/parser/mistral.py`, `A/vllm/reasoning/mistral_reasoning_parser.py`, `A/vllm/tool_parsers/mistral_tool_parser.py`, `A/rust/src/parser/src/{reasoning,tool}/mistral.rs` |
| A tests (other Tekken tokenizers, not Nano) | `A/tests/tokenizers_/test_mistral.py` (v13 `Magistral-Small-2509`; v15 `Mistral-Small-4-119B-2603` at `:2303-2395`), `A/tests/parser/mistral/test_reasoning.py`, `A/rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` + `A/rust/src/chat/tests/roundtrip.rs:600-617` (labelled "tekken v15"), `A/rust/src/parser/src/unified/hf/fixtures/generate_differential.py:135-161,458-475` |
| A dependency pins | `A/requirements/common.txt:38`, `A/rust/Cargo.toml:127`, `A/rust/Cargo.lock:4534-4550,4650-4663` |
| A request plumbing for `reasoning_effort` | `A/vllm/renderers/params.py:29,68-76`, `A/vllm/renderers/base.py:608-620`, `A/vllm/renderers/mistral.py:61-70,121-123` |
| B converter | `B/conversion/base.py` (`_set_vocab_mistral`), `B/conversion/mistral.py`, `B/conversion/nemochonk.py:58-59` (`set_vocab` -> `_set_vocab_mistral`, nothing Nano-specific), `B/conversion/llava.py`, `B/gguf-py/gguf/vocab.py` (`MistralVocab`) |
| B runtime tokenizer | `B/src/llama-vocab.cpp`, `B/src/unicode.cpp` |
| B chat template + parser | `B/models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja`, `B/common/chat.cpp`, `B/common/parsers/ministral3.cpp`, `B/common/jinja/` |

Tags: **[A]** read in the fork, **[B]** read in llama.cpp, **[A+B]** both, **[GUESS]** inference (reason given).

## 0. The most important fact: the reference tokenizer is NOT in either repo

- (A) does not vendor `mistral-common`. All encoding, decoding and chat rendering is delegated to it:
  `MistralCommonBackend.from_pretrained(...)` then `tokenizer.instruct_tokenizer.tokenizer`
  [A] `A/vllm/tokenizers/mistral.py:239-256`; chat rendering is
  `transformers_tokenizer.apply_chat_template(...)` which reaches mistral-common's
  `ChatCompletionRequest.from_openai` [A] `A/vllm/tokenizers/mistral.py:428-441`.
- Pinned versions: `mistral_common[image] >= 2.0.0rc1` [A] `A/requirements/common.txt:38`; README repeats
  "`mistral-common >= 2.0.0rc1` (`tekken.json` v15)" [A] `A/README.md:92`. The test lock files still pin
  `mistral-common==1.13.0` [A] `A/requirements/test/cuda.txt:3555` (stale lock, older than the floor).
  Rust side: crate `tekken = "0.2.0"` [A] `A/rust/Cargo.toml:127`, wrapped by
  `A/rust/src/tokenizer/src/tekken.rs`; the Rust loader prefers `tokenizer.json` when present because
  "newer `tekken.json` files can outgrow the `tekken` crate" [A] `A/rust/src/text/src/backend/hf/model_files.rs:386-394`.
  The crate source is not vendored either, but the lock file records its dependency chain:
  `tekken 0.2.0 -> tiktoken-rs 0.9.1 -> fancy-regex 0.13.0` (+ `regex`) [A] `A/rust/Cargo.lock:4534-4550,4650-4663`.
  This is the only in-repo confirmation on the A side that Tekken = tiktoken BPE over a backtracking
  (`fancy-regex`) pre-split.
- The Nano checkpoint directory holds only `params.json`, `tekken.json`, the safetensors shards and their index
  [A] `A/README.md:103-110`: no `tokenizer.json`, no `chat_template.jinja`. So on the A side the chat format
  exists only inside mistral-common (selected by the tokenizer version stored in `tekken.json`).
- (B) also imports mistral-common at conversion time (`MistralVocab`) [B] `B/gguf-py/gguf/vocab.py:752-807`
  and only re-implements the runtime in C++.
- Neither repo contains the Nano `tekken.json`. The designation "n4-v6" appears in neither repo.

Consequence: everything below about the *file contents* (pattern string, number of special tokens, ids of
individual special tokens) must be READ FROM `tekken.json` AT LOAD TIME, never hard-coded. Section 9 lists
load-time assertions that turn each unverified assumption into a hard failure instead of garbage text.

## 1. tekken.json schema and id layout

### 1.1 Fields the two repos actually touch

```
tekken.json
  config.pattern            : string, the pre-split regex            [B] B/conversion/base.py:3130-3131
  special_tokens[]          : { rank:int, token_str:string, is_control:bool }
                                                                      [B] B/conversion/llava.py:67-69 (rank, token_str)
                                                                      [A] A/rust/src/tokenizer/src/tekken.rs:94-98 (all three)
  vocab[] entries           : { rank:int, token_bytes:base64 string, token_str:string|null }
                                                                      [A] A/rust/src/tokenizer/src/tekken.rs:87-93
```
Constructor arguments of the Tekken tokenizer, in order: `(vocab, special_tokens, pattern, vocab_size,
num_special_tokens, version, ...)` [A] `A/rust/src/tokenizer/src/tekken.rs:99-107`.

[GUESS — recalled from mistral-common, not present in either repo] the JSON key holding the BPE entries is
`"vocab"`, and `config` also carries `num_vocab_tokens`, `default_vocab_size`, `default_num_special_tokens`
and `version` (expected `"v15"` here; the version enum value is confirmed by
`getattr(TokenizerVersion, "v15", None)` [B] `B/conversion/mistral.py:74` and README [A] `A/README.md:92`).
There may also be image/audio sub-configs (out of scope).

### 1.2 Id layout (firm)

```
N_special = num_special_tokens                      (from tekken.json config; value for Nano UNKNOWN, see 1.3)
V         = the TOKENIZER's vocab size              (mistral-common `n_words`, [B] B/gguf-py/gguf/vocab.py:803;
                                                     comes from tekken.json config, key name [GUESS] default_vocab_size)
N_bpe     = V - N_special                           number of BPE ranks actually used
V_model   = params.json vocab_size = 262144         (embedding / unembedding rows)
[GUESS] V == V_model. Neither repo compares the two (B only asserts token count == n_words,
        B/conversion/base.py:3125-3127). Assert it at load (section 9, item 3); never derive N_bpe from V_model.

id in [0, N_special)        : special/control token, id == special_tokens[].rank
id in [N_special, V)        : BPE token, id == N_special + rank
rank in [0, 256)            : the single byte `rank`
rank in [256, N_bpe)        : a multi-byte merge, bytes = base64decode(token_bytes)
```
- Specials first, then BPE tokens in rank order: `for token_id in range(num_special_tokens)` yields the
  control tokens, followed by the non-special tokens in order; total must equal `vocab_size`
  [B] `B/gguf-py/gguf/vocab.py:841-859`, `B/conversion/base.py:3120-3127`.
- `id = num_special_tokens + rank`: `shift + tokenizer._tekken_token2id_nospecial[t_bytes]`
  [A] `A/vllm/tokenizers/mistral.py:195-201`; `_vocab.index(token) + num_special_tokens`
  [B] `B/gguf-py/gguf/vocab.py:866-870`. **[A+B]**
- `vocab_size` counts specials: the Rust unit test builds 256 byte tokens + 1 special and passes
  `vocab_size=257, num_special_tokens=1` [A] `A/rust/src/tokenizer/src/tekken.rs:87-107`; B iterates merges
  over `range(256, vocab_size - num_special_tokens)` [B] `B/gguf-py/gguf/vocab.py:935`. **[A+B]**
- Ranks 0..255 are the raw bytes: B's merge extraction starts at rank 256 [B] `B/gguf-py/gguf/vocab.py:935`;
  A's test vocab uses `rank = byte` [A] `A/rust/src/tokenizer/src/tekken.rs:87-92`. **[A+B]**
- Special slots not defined in the file get the filler name `<SPECIAL_{id}>` (seen as
  `<SPECIAL_20>..<SPECIAL_31>` and `<SPECIAL_36>..<SPECIAL_999>` for another Tekken tokenizer)
  [A] `A/tests/tokenizers_/test_mistral.py:87-92`.
- [GUESS — mistral-common recollection] the `vocab` array may hold MORE entries than `N_bpe`; only the first
  `N_bpe` (by rank) are used. Consistent with [B] `vocab.py:935` but not directly readable. Implement: truncate
  to `N_bpe` and assert `vocab[i].rank == i`.
- A special token's id is its `rank` field: B looks up `[IMG_BREAK]` by scanning `special_tokens[]` for the
  `token_str` and returning `int(entry["rank"])` as the token id [B] `B/conversion/llava.py:61-69`.
- Embedding table rows = `V_model` = 262144; if `V == V_model` (to be asserted) every id in `[0, V)` indexes the
  embedding directly.

### 1.3 Special token ids

Read for OTHER Tekken tokenizers in (A), not for Nano:

| id | token | id | token |
|---|---|---|---|
| 0 | `<unk>` | 11 | `<pad>` |
| 1 | `<s>` (BOS) | 12 | `[IMG_BREAK]` |
| 2 | `</s>` (EOS) | 13 | `[IMG_END]` |
| 3 | `[INST]` | 14..16 | `[PREFIX]` `[MIDDLE]` `[SUFFIX]` |
| 4 | `[/INST]` | 17 | `[SYSTEM_PROMPT]` |
| 5 | `[AVAILABLE_TOOLS]` | 18 | `[/SYSTEM_PROMPT]` |
| 6 | `[/AVAILABLE_TOOLS]` | 19 | `[TOOL_CONTENT]` |
| 7 | `[TOOL_RESULTS]` | 32 | `[ARGS]` |
| 8 | `[/TOOL_RESULTS]` | 33 | `[CALL_ID]` |
| 9 | `[TOOL_CALLS]` | 34 | `[THINK]` |
| 10 | `[IMG]` | 35 | `[/THINK]` |

- Full list with `N_special = 1000` for `mistralai/Magistral-Small-2509` (Tekken v13)
  [A] `A/tests/tokenizers_/test_mistral.py:60,66-92`.
- Same tokenizer, token-level: `<s>[SYSTEM_PROMPT]I am an AI[/SYSTEM_PROMPT][INST]Hello world ![/INST]` =
  `[1, 17, 1073, 1855, 1420, 26554, 18, 3, 22177, 4304, 2662, 4]`
  [A] `A/tests/tokenizers_/test_mistral.py:233,238` (note `1073 = 1000 + 0x49 'I'`, confirming id = N_special + rank).
- Same tokenizer, digits and punctuation are single-byte tokens with id `1000 + byte`: `"20,"` inside tool JSON is
  the ids `1050, 1048, 1044` (`'2'`=0x32=50, `'0'`=48, `','`=44) [A] `A/tests/tokenizers_/test_mistral.py:2085-2087`
  with the matching token strings `"2"`, `"0"`, `","` at `:1244-1246`.
- `mistralai/Mistral-Large-4-1T-A52B` (vocab 204800), which A itself labels "tekken v15"
  [A] `A/rust/src/chat/tests/roundtrip.rs:600-604`: the recorded generation
  `[THINK]Need call the weather and add tools.[/THINK]{"answer":"sunny"}` has the ids
  `[34, 60332, 4811, 1327, 29317, 1413, 2867, 12017, 1046, 35, 3745, 29916, 1951, 44915, 7167, 23665, 2]`
  [A] `A/rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.json` (`generation_token_ids`,
  `all_stop_token_ids = [2]`). Read off: `[THINK]`=34, `[/THINK]`=35, `</s>`=2. **[GUESS: derived]** the id
  before `[/THINK]` is `1046 = 1000 + 0x2E` for the lone piece `.`, i.e. `N_special = 1000` also for this
  v15 tokenizer (the 8 ids between 34 and 35 match the 8 pre-split pieces `Need| call| the| weather| and| add| tools|.`).
- Nano's params.json image token ids 10/12/13 match `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` in this table.

**[GUESS]** Nano uses the same ids for the tokens in the table and `N_special = 1000` (reason: identical in a v13
tokenizer and, for the ids that can be read, in a v15 tokenizer, and consistent with Nano's own 10/12/13).
NOT confirmed for Nano. `[MODEL_SETTINGS]` / `[/MODEL_SETTINGS]` do not appear in any id table, test or source
file of (A) at all (the only occurrence in either repo is B's template line 37): their ids are UNKNOWN (if the
v13 layout is otherwise kept they would have to sit in a former `<SPECIAL_n>` filler slot, 20..31 or >= 36 —
that is all that can be said). Resolve every special id by `token_str` lookup in `tekken.json` at load.

BOS/EOS/UNK/PAD ids come from the tokenizer object (`bos_id`, `eos_id`, `unk_id`, `pad_id`; pad falls back to
EOS when it is -1) [B] `B/gguf-py/gguf/vocab.py:874-890`, [A] `A/vllm/tokenizers/mistral.py:314-324`.

## 2. Encode (text segment -> ids)

`encode(text, bos, eos)`: ids of the text, optionally with BOS in front; A always calls it with `eos=False`
[A] `A/vllm/tokenizers/mistral.py:400`. B writes `add_bos = true`, `add_eos = false` [B] `B/conversion/base.py:3155-3156`.

### 2.1 Special tokens are never matched inside text

"Tekken never matches control tokens in input text, so every policy encodes the same": the Rust wrapper ignores
its added-tokens policy argument entirely, and its test checks that the literal text `"user <control> text"`
produces no control id and round-trips [A] `A/rust/src/tokenizer/src/tekken.rs:32-43,112-123`. (The three
arguments of the underlying `encode` are `(text, add_bos, add_eos)`, NOT an allow-special switch —
[GUESS: derived from the call sites, the crate source is not vendored]: the wrapper
calls `encode(text, add_special_tokens, false)` and `encode(token, false, false)` [A] `tekken.rs:40-42,60`,
the Python side calls `encode(text, bos=add_special_tokens, eos=False)` [A] `A/vllm/tokenizers/mistral.py:400`
and `tokenizer.tokenizer.encode(text, False, False)` [A] `A/tests/parser/mistral/test_reasoning.py:73`. There is
no API at all for matching specials in text.) So a user typing `[INST]` or `</s>` gets ordinary BPE tokens.
B reaches the same result by tokenizing user-supplied template parts with `parse_special = false` and only
template-literal parts with `parse_special = true` [B] `B/tools/server/server-common.cpp:1169-1171`. **[A+B]**

A's own tests build generated sequences exactly this way: special ids inserted directly
(`tokenizer.instruct.BEGIN_THINK` / `END_THINK`), each text run between them encoded on its own with
`encode(run, False, False)` [A] `A/tests/parser/mistral/test_reasoning.py:55-92`.

=> Our engine must build prompts at TOKEN level (section 4): emit special ids directly, BPE-encode each text
segment between them with no special-token scanning. Do not render a string and re-scan it.

### 2.2 No normalization

No NFC/NFKC, no lower-casing, no space prefix, no space insertion around control tokens: the Tekken decode of
the chat is `<s>[INST]Hello world ![/INST]`, where the SentencePiece variant shows inserted `▁`
[A] `A/tests/tokenizers_/test_mistral.py:213-214`. B: `clean_spaces = false` for tekken
[B] `B/src/llama-vocab.cpp:2664-2675`. Input is the UTF-8 byte string as given.

### 2.3 Pre-split regex

The text is cut into consecutive "pieces" by repeatedly matching `config.pattern` from left to right
(first alternative that matches wins, Perl-style backtracking, not longest-match). BPE never crosses a piece
boundary. The backend is tiktoken ([B] reads `tokenizer._model._mergeable_ranks`, a tiktoken `Encoding`
attribute, `B/gguf-py/gguf/vocab.py:928`; [A] the Rust `tekken` crate depends on `tiktoken-rs`, which depends
on `fancy-regex` — a backtracking engine with look-around — `A/rust/Cargo.lock:4534-4550,4650-4663`).
The "leftmost alternative wins / backtracking" reading is therefore **[GUESS: fancy-regex semantics]** backed by
that dependency, not by code in either repo.

Two pattern families are known to B; which one a file uses is decided by a substring test on `config.pattern`
[B] `B/conversion/base.py:3129-3136`:

```
if "\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))" in pattern  -> "tekken-num3"   (comment: "newer tekken.json")
else                                                     -> "tekken"
```
Which branch Nano takes is not recorded in either repo (OPEN QUESTION 1). Implement both, select by the same
substring test, and refuse to run on any pattern string that is not byte-identical to one you have implemented.
Hints only: B's comment calls the grouped form "newer tekken.json" [B] `B/conversion/base.py:3132`; the v13
tokenizer `Magistral-Small-2509` behaves like the single-digit form (`20` -> tokens `"2"`, `"0"`; consistent
with, not proof of, that pattern) [A] `A/tests/tokenizers_/test_mistral.py:1243-1246`. Neither settles Nano.

Original "tekken" pattern, as recorded in B's comment ("original regex from tokenizer.json", from
Mistral-Nemo) [B] `B/src/llama-vocab.cpp:452-453`:

```
A1  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
A2 |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
A3 |\p{N}
A4 | ?[^\s\p{L}\p{N}]+[\r\n/]*
A5 |\s*[\r\n]+
A6 |\s+(?!\S)
A7 |\s+
```
"tekken-num3": identical except A3, described by B as
`...|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|...` [B] `B/src/llama-vocab.cpp:460-464`.
Only the first half is certain to be in the file (it is the substring the converter tests for); the
`\p{N}{1,2}` alternative is B's paraphrase.

Exact matcher, per alternative (my restatement of the regex semantics — **[GUESS: derived]**, verify against
mistral-common on a test corpus). All classes are over Unicode code points:
`U = Lu|Lt|Lm|Lo|M`, `W = Ll|Lm|Lo|M`, `P = not(CR, LF, L, N)`, `X = not(whitespace, L, N)`.

```
match_piece(cp[], p) -> end index:
 A1: for use_prefix in (true if cp[p] in P, then false):
        s = p + (use_prefix ? 1 : 0)
        uMax = length of maximal run of U starting at s
        for u = uMax down to 0:                      # U* is greedy and backtracks
            if cp[s+u] in W:
                return s + u + (length of maximal run of W starting at s+u)
 A2: for use_prefix in (true if cp[p] in P, then false):
        s = p + (use_prefix ? 1 : 0)
        uMax = maximal run of U at s
        if uMax >= 1: return s + uMax + (maximal run of W at s+uMax)
 A3 (tekken):      if cp[p] in N: return p+1
 A3 (tekken-num3): if cp[p] in N: n = maximal run of N at p; k = ((n-1) mod 3) + 1; return p+k
                   # "1234567" -> "1","234","567" (right-aligned groups of 3)
 A4: s = p + (cp[p]==' ' and cp[p+1] in X ? 1 : 0)
     if cp[s] in X: e = s + maximal run of X; e += maximal run of {CR, LF, '/'} at e; return e
 A5: r = maximal run of whitespace at p; if it contains CR or LF: return index just after the LAST CR/LF in it
 A6: r = maximal whitespace run length at p (>=1)
     if run reaches end of text: return p+r
     if r >= 2: return p+r-1                          # leave one whitespace char for the next piece
 A7: return p + maximal whitespace run (only reached for a single whitespace char before a non-space)
```
Examples: `"Hello world !"` -> `Hello`, ` world`, ` !`; `"XMLHttp"` -> one piece; `"HELLO"` -> A2;
`"\n  foo"` -> `\n`, ` `, ` foo`. Every code point is covered by some alternative, so no text is dropped
(tiktoken encodes only regex matches, so a gap would silently lose characters — **[GUESS: tiktoken knowledge]**).

Check of the restated matcher against real Tekken output (v13 tokenizer, per-token strings of an encoded chat)
[A] `A/tests/tokenizers_/test_mistral.py:1195-1254`: `{"temperature": 20, "unit": "celsius"}` comes out as
`{"` `temperature` `":` ` ` `2` `0` `,` ` "` `unit` `":` ` "` `c` `elsius` `"}`. Every token boundary is either a
piece boundary predicted by A1..A7 (`{"`|`temperature`|`":`|` `|`2`|`0`|`,`|` "`|`unit`|`":`|` "`|`celsius`|`"}`)
or a BPE split inside one piece (`celsius` -> `c`+`elsius`); in particular the lone ` ` before a digit (A7), the
` "` piece (A4 with the optional space) and `get_weather` -> `get` | `_weather` -> `get`,`_`,`weather`
(`:1228-1230`, A1 with a `_` prefix) behave as derived above.

Details that are NOT in the repos and need the Unicode tables to match tiktoken's regex engine
(**[GUESS]**, OPEN QUESTION 2): `\s` = Unicode `White_Space`; `\p{N}` = Nd|Nl|No; Unicode version of the tables.

B deviation (do not copy): llama.cpp replaces the cased-letter classes by ASCII-only tests
`((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+` and, for `tekken`, splits `\p{N}` in a separate
custom pass [B] `B/src/llama-vocab.cpp:455-457`, `B/src/unicode.cpp:1223-1259` (for `tekken-num3` the digit
alternatives stay inline in the single regex, `B/src/llama-vocab.cpp:463-465`). That is wrong for non-ASCII cased letters
(e.g. `É`, Cyrillic, Greek), and B lists the texts where its TEKKEN pre-tokenizer disagrees with the reference
[B] `B/tests/pre-tokenizer/known-mismatches.txt:9` (entry `20 TEKKEN: ...`, reference tokenizer
`mistralai/Mistral-Nemo-Base-2407` per `B/scripts/gen-pre-tokenizer-tests.py:46`; there is no such test entry for
`tekken-num3`). The original pattern (A side) is what the checkpoint was trained with.

### 2.4 BPE inside one piece (tiktoken-style, rank-based)

`rank(bytes) -> int` is the map from the first `N_bpe` vocab entries. For a piece `b[0..n)` (UTF-8 bytes):

```
encode_piece(b):
    if b in rank: return [N_special + rank[b]]            # whole-piece shortcut
    parts = [ b[0:1], b[1:2], ..., b[n-1:n] ]             # start from single BYTES, not code points
    loop:
        best = argmin over adjacent i of rank.get(parts[i] + parts[i+1], INF)   # leftmost on ties
        if rank of best is INF: break
        parts[best] = parts[best] + parts[best+1]; delete parts[best+1]
    return [ N_special + rank[x] for x in parts ]         # every x is in rank: single bytes always are
```
- The priority of a merge is the rank of the CONCATENATED byte string in the vocab; there is no separate merge
  table in tekken.json. B has to synthesize one: for each rank-`i` token it lists every split whose two halves
  are both tokens, ordered by `i` then by `(rank(left), rank(right))` [B] `B/gguf-py/gguf/vocab.py:922-980`,
  then runs classic merge-list BPE with a priority queue ordered by `(merge index, left position)`
  [B] `B/src/llama-vocab.cpp:270-275,797-825,880-900`.
- Whole-piece shortcut: B sets `ignore_merges = true` for tekken and emits the piece directly when it is a vocab
  token [B] `B/src/llama-vocab.cpp:2668,2674,773-776`. That mirrors tiktoken (**[GUESS: tiktoken knowledge]**
  for the A side; [B] for the behaviour).
- The pseudocode above (min rank of concatenation, leftmost tie-break) is **[GUESS: tiktoken knowledge]**
  for the exact tie-breaking; B's variant can differ from it only when two different splits produce the same
  merged token at overlapping positions. Prefer the tiktoken form; cross-check on a corpus (OPEN QUESTION 3).
- Symbols start as single bytes in both (B's symbols are code points of the byte-to-unicode-mapped string,
  i.e. one per original byte) [B] `B/src/llama-vocab.cpp:786-796`, `B/gguf-py/gguf/vocab.py:726-749,918-920`.

Implementation notes (exploitable): pieces repeat heavily, so cache `piece bytes -> id list`; the naive
loop is O(n^2) per piece and pieces from A4 (long punctuation runs) or A1 (long CJK runs) can be long, so use a
linked list + heap for pieces above ~64 bytes; rank lookup is a byte-string hash map with ~262k entries.

## 3. Decode (ids -> text)

```
decode(ids, keep_special):
    out = bytes()
    for id in ids:
        if id < N_special: if keep_special: out += utf8(special_name[id])   # else skipped
        else:              out += token_bytes[id - N_special]
    return utf8_decode(out, invalid -> U+FFFD)
```
- The pseudocode is **[GUESS: mistral-common/tiktoken recollection]** for the byte concatenation and the
  U+FFFD replacement; what the repos show is only its observable behaviour: a token that ends inside a UTF-8
  sequence decodes on its own to text containing U+FFFD [A] `A/vllm/tokenizers/mistral.py:550-553`, and BPE ids
  map to bytes by `id - N_special` (section 1.2).
- Two policies are used by A: `SpecialTokenPolicy.Keep` and `Ignore`
  [A] `A/rust/src/tokenizer/src/tekken.rs:45-53`.
- A single token can end in the middle of a UTF-8 sequence. A detects U+FFFD in per-token pieces and switches
  to raw byte pieces [A] `A/vllm/tokenizers/mistral.py:550-562`. For streaming, keep a byte buffer and only
  flush complete UTF-8 sequences.
- For chat output A drops all special tokens EXCEPT `[TOOL_CALLS]`, `[ARGS]`, `[THINK]`, `[/THINK]`, which
  are kept so the parsers can see them [A] `A/vllm/tokenizers/mistral.py:466-479,520-543`. Recommended: do not
  go through text at all for these four; branch on the token id (section 6).
- No space clean-up on decode [B] `B/src/llama-vocab.cpp:2667,2673`.

## 4. Chat template as a token-level grammar

Source: [B] `B/models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja` (116 lines; first line:
"Mistral tokenizer v15: system prompt, tools, model settings, then the conversation"). B selects this file
when the tokenizer version is v15, unless the model directory ships its own `chat_template.jinja`
[B] `B/conversion/mistral.py:74-75`, `B/conversion/base.py:3158-3176`. A renders with mistral-common, whose
v15 code is not in the repo, so the grammar below is **[B]**; the pieces A does show (v13 tokenizer) agree:
`<s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT][AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS][INST]..[/INST]`,
`[TOOL_CALLS]name[ARGS]{json}</s>`, `[TOOL_RESULTS]..[/TOOL_RESULTS]`, `[THINK]..[/THINK]`
[A] `A/tests/tokenizers_/test_mistral.py:238,452,1143-1255,2254`.

Notation: UPPERCASE = one special token id; `T(x)` = `encode(x, bos=False, eos=False)` (section 2).
The template emits no whitespace or newlines of its own: every tag uses `{%-`/`{{-`, and the engine strips the
single trailing newline [B] `B/common/jinja/lexer.cpp:55-59,132-138`.

```
prompt     := BOS  [system]  [tools]  settings  turn*
system     := SYSTEM_PROMPT  sys_body  /SYSTEM_PROMPT            ; iff messages[0].role == "system"   (jinja:12-28)
sys_body   := T(content)                                        ; content is a string
            | ( T(text) | THINK T(thinking) /THINK )*           ; content is a list of text/thinking blocks
tools      := AVAILABLE_TOOLS  T(json(tools))  /AVAILABLE_TOOLS  ; iff tools is a non-empty list      (jinja:33-35)
settings   := MODEL_SETTINGS  T('{"reasoning_effort": "' + effort + '"}')  /MODEL_SETTINGS  ; ALWAYS  (jinja:37)
turn       := user | assistant | tool
user       := INST  ( T(content) | ( T(text) | IMG )* )  /INST                                        (jinja:53-70)
assistant  := ( T(content) | ( T(text) | THINK T(thinking) /THINK )* )?
              ( TOOL_CALLS  T(name)  ARGS  T(arguments) )*
              EOS                                                                                     (jinja:73-106)
tool       := TOOL_RESULTS  T(string(content))  /TOOL_RESULTS                                         (jinja:109-110)
```

Rules attached to the grammar:
- `effort` in {`low`, `high`, `max`}; anything else raises; undefined/none -> `high` [B] jinja:2-7.
  The settings text is exactly `{"reasoning_effort": "high"}`: one space after the colon, no other spaces.
- The settings block comes after system and tools and before the first turn, once per prompt [B] jinja:37.
- `json(tools)` = JSON with separators `", "` and `": "`, key order as given, non-ASCII not escaped
  [B] `B/common/jinja/value.cpp:306-326` (defaults of `tojson`). A's v13 decode shows the same style:
  `[{"type": "function", "function": {"name": "get_weather", ...}}]` [A] `A/tests/tokenizers_/test_mistral.py:452`.
- A normalizes tool definitions before serializing: a tool given without `description`/`parameters` is
  rendered with `"description": ""` and `"parameters": {}` [A] `A/tests/tokenizers_/test_mistral.py:2137-2143`
  (v13 tokenizer). B's template serializes the client's object unchanged. To match A, fill those two defaults.
- Tool call arguments: a non-string is serialized with the same `json`; an empty string becomes `{}`;
  a string is used verbatim [B] jinja:95-102. No call id is emitted (`[CALL_ID]` is unused; "only the v11
  encoder writes one" [A] `A/rust/src/parser/src/tool/mistral.rs:33,90-94`).
- Multiple tool calls: `TOOL_CALLS name ARGS args` repeated, nothing in between, then one EOS [B] jinja:92-106.
- A system message is only accepted at index 0; any other role name raises [B] jinja:12,112-113.
- Role alternation is validated over user messages and assistant messages WITHOUT tool calls: these must
  alternate user, assistant, user, ... starting with user; tool messages and assistant-with-tool-calls are
  not counted [B] jinja:40-48.
- An assistant message with no content and no tool calls raises (ChonkStream since 1.3.1: except as the last message it is an
  empty turn, only its `</s>`; see `chat_error`); a user message whose content is an empty
  list raises; an empty user string gives `INST /INST` [B] jinja:54-56,68-69,74-76.
- There is NO generation-prompt token. After the last `/INST` (or `/TOOL_RESULTS`) the model continues
  directly. `add_generation_prompt` is not referenced by the template. A agrees for the Mistral format in
  general: its template-derived parser config anchors the assistant turn at `[/INST]` or `[/TOOL_RESULTS]`
  [A] `A/rust/src/parser/src/unified/hf/fixtures/generate_differential.py:135-137`, and the first GENERATED id
  recorded for a v15 tokenizer is `[THINK]` (34) [A] `.../grammar_replay/Mistral-Large-4-1T-A52B.json`. **[A+B]**
- Every assistant turn in the history ends with EOS (`</s>`); EOS is also the only end-of-turn/stop token
  (stop id 2 on another Mistral model: [A] `Mistral-Large-4-1T-A52B.json` `all_stop_token_ids`).
- Exactly one BOS: B strips the template's leading BOS when the tokenizer adds one itself
  [B] `B/common/chat.cpp:1313-1318`, `B/tools/server/server-common.cpp:1166-1168`.
- Past assistant reasoning is replayed as a `thinking` block BEFORE the text: B turns `reasoning_content`
  into `{type: thinking}` followed by `{type: text}` [B] `B/common/parsers/ministral3.cpp:17-44` (this handler
  is chosen because the template contains `[SYSTEM_PROMPT]`, `[TOOL_CALLS]`, `[ARGS]` and no `[CALL_ID]`
  [B] `B/common/chat.cpp:1468-1474`). A: an assistant message with `reasoning`/`reasoning_content` renders
  `[THINK]2+2 equals 4[/THINK]` [A] `A/tests/tokenizers_/test_mistral.py:2232-2254` (v13 tokenizer; the test
  only checks that the block is present, not its position). **[A+B]** for "reasoning is replayed as a
  `[THINK]..[/THINK]` block", **[B]** only for "before the text".
- Segment boundaries. B tokenizes the rendered prompt part by part: consecutive parts of the same kind
  (template literal vs. request input) are joined first [B] `B/common/jinja/runtime.h:818-839`, then each part
  is tokenized on its own, input parts without special-token parsing [B] `B/tools/server/server-common.cpp:1169-1171`.
  So in B a BPE piece can never span a template/input boundary, but two consecutive text blocks of one content
  list are concatenated and BPE-encoded once. Whether mistral-common encodes consecutive text chunks separately
  is unknown (OPEN QUESTION 6). Single-string contents are unaffected.
- Tool-definition key order: B emits the client's JSON object in the client's key order. A re-serializes through
  mistral-common's request model; the only order visible in the repo is
  `{"type", "function": {"name", "description", "parameters"}}` [A] `A/tests/tokenizers_/test_mistral.py:452`
  (v13). **[GUESS]** emit that order regardless of the client's order to match A.

### 4.1 Reasoning effort

- Carried to the model only through the `settings` block above [B] jinja:37.
- Allowed values for Nano: `low`, `high`, `max` [B] jinja:5; A README: "`reasoning_effort` (`low`, `high`, `max`)"
  [A] `A/README.md:56,229`. **[A+B]**
- A's request-level check is WIDER than that and is not the per-model check: the API field is the literal set
  `none, minimal, low, medium, high, xhigh, max` [A] `A/vllm/renderers/params.py:29`, and all seven pass
  `validate_request_params`, which tests membership in mistral-common's `ReasoningEffort` enum
  [A] `A/vllm/tokenizers/mistral.py:184-192`, `A/tests/tokenizers_/test_mistral.py:2279-2289`. The value is then
  forwarded untouched as a kwarg to mistral-common's `from_openai` [A] `A/vllm/tokenizers/mistral.py:428-441`
  (test with a v15 tokenizer: `A/tests/tokenizers_/test_mistral.py:2303-2377`); an omitted value is NOT
  forwarded (the kwarg is only added `if effort is not None` [A] `A/vllm/renderers/base.py:608-620`), so the
  default is applied inside mistral-common. A server option can also rewrite efforts before rendering
  (`map_reasoning_effort`, [A] `A/vllm/renderers/params.py:68-76`).
- The per-model restriction to `low/high/max` therefore lives in mistral-common / the tokenizer file on the A
  side (not readable). It is model-specific: other v15-tokenizer models accept only `none` and `high`
  [A] `A/recipes/models/mistralai/Mistral-Small-4-119B-2603.yaml:204-206,250-251` (that tokenizer is the "v15
  tokenizer" of `A/tests/tokenizers_/test_mistral.py:2311-2314`). What A does for Nano with `none`, `minimal`,
  `medium`, `xhigh` (reject, or map) is unknown; our engine should reject them like B does.
- DEFAULT DIFFERS: B's template defaults to `high` [B] jinja:2-4; A's README says "defaults to `"low"` when
  omitted" [A] `A/README.md:229`. A's benchmark numbers were taken with `reasoning_effort="high"`
  [A] `A/README.md:333`. The default lives in mistral-common (not in the repo), so what A emits when the field
  is omitted (a `low` block, or no block) is not readable (OPEN QUESTION 5). Our engine: always emit the block
  with an explicit value; make the default a front-end setting.

## 5. Worked example: [system, user], reasoning effort high, ready for generation

Messages: system = `You are a helpful assistant.`, user = `What is 2+2?`, no tools.

```
pos  token                                   id
0    <s>                                     BOS                (1  [GUESS], section 1.3)
1    [SYSTEM_PROMPT]                         lookup             (17 [GUESS])
     T("You are a helpful assistant.")       BPE ids, each >= N_special
     [/SYSTEM_PROMPT]                        lookup             (18 [GUESS])
     [MODEL_SETTINGS]                        lookup             (UNKNOWN id)
     T('{"reasoning_effort": "high"}')       BPE ids
     [/MODEL_SETTINGS]                       lookup             (UNKNOWN id)
     [INST]                                  lookup             (3  [GUESS])
     T("What is 2+2?")                       BPE ids
T-1  [/INST]                                 lookup             (4  [GUESS])
---- prefill these T tokens; sample position T onwards ----
```
Rendered string form: `<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST]`

BPE ids for the three text segments cannot be given: they depend on the Nano `tekken.json`, which is not in
either repo. Pre-split of the segments under the pattern of 2.3: `You| are| a| helpful| assistant|.`;
`{"|reasoning|_effort|":| "|high|"}`; `What| is| |2|+|2|?` (the last is identical for both digit variants).
Pieces are then BPE-encoded independently (2.4); a piece that is not itself a vocab token (possibly
`_effort`) becomes several ids. Sanity check of the piece rule against A: `Hello world !` is 3 ids after BOS
for another Tekken tokenizer [A] `A/tests/tokenizers_/test_mistral.py:116-122`, matching `Hello| world| !`.

Expected continuation (section 6): `[THINK]` reasoning `[/THINK]` answer `</s>`, or with tools
`[THINK]..[/THINK]` optional text `[TOOL_CALLS]name[ARGS]{...}` ... `</s>`.

With tools, `[AVAILABLE_TOOLS] T(json(tools)) [/AVAILABLE_TOOLS]` goes between `[/SYSTEM_PROMPT]` and
`[MODEL_SETTINGS]`. Without a system message the sequence starts `<s>[MODEL_SETTINGS]...`.

Next turn: append the assistant turn exactly as grammar `assistant` (generated ids can be reused verbatim,
they already end in EOS), then `[INST] T(next user text) [/INST]`. The prefix up to the previous EOS is
unchanged, so recurrent state / caches stay valid (prompt caching works by longest common id prefix).

## 6. Output format and parsing (what the model generates)

```
output    := [ THINK  reasoning_tokens  /THINK ]  content_tokens  ( TOOL_CALLS name_tokens ARGS json_tokens )*  EOS
```
- `--reasoning-parser mistral` "extracts `[THINK]...[/THINK]` traces into `message.reasoning`"
  [A] `A/README.md:216`; the registered name `mistral` maps to `MistralParserReasoningAdapter`, i.e. the same
  `MistralParser` engine as the tool parser [A] `A/vllm/reasoning/__init__.py:143-146`,
  `A/vllm/tool_parsers/__init__.py:173-176`, `A/vllm/parser/engine/registered_adapters.py:142-145`.
- Encoding choice: if `[THINK]` is in the vocab the parser uses the special tokens (v13+), matched by token id
  as well as by text [A] `A/vllm/parser/mistral.py:197-207,324-327`.
- State machine [A] `A/vllm/parser/mistral.py:221-295`:

```
start: CONTENT
CONTENT   --[THINK]-->       REASONING
REASONING --[THINK]-->       REASONING        (duplicate start ignored)
REASONING --[/THINK]-->      CONTENT          (reasoning ends)
CONTENT   --[/THINK]-->      CONTENT          (stray end ignored)
REASONING --[TOOL_CALLS]-->  TOOL_NAME        (reasoning ends implicitly, call starts)
CONTENT   --[TOOL_CALLS]-->  TOOL_NAME        (call starts)
TOOL_NAME --[ARGS]-->        TOOL_ARGS        (separator consumed)
TOOL_NAME --"{"-->           TOOL_ARGS        (fallback: brace kept as first char of the arguments)
TOOL_ARGS --[TOOL_CALLS]-->  TOOL_NAME        (previous call ends, next starts)
```
- The model itself emits `[THINK]`; it is not pre-filled in the prompt. Reasoning is optional: output that
  never contains `[THINK]` is all content [A] `A/rust/src/parser/src/reasoning/mistral.rs:61-69,139-150`.
  Unterminated `[THINK]...` is all reasoning [A] `:84-92`.
- The classifier always starts in CONTENT for the generated ids, whatever the prompt contains: a closed
  `[THINK]..[/THINK]` block inside the prompt (replayed history, reasoning system prompt) must not change the
  start state [A] `A/tests/parser/mistral/test_reasoning.py:378-419`. Run the state machine over generated ids
  only.
- Trailing whitespace of the reasoning text is stripped; whitespace-only content before tool calls is dropped
  [A] `A/vllm/parser/mistral.py:291-294`.
- Tool call arguments = the first complete JSON value after `[ARGS]`; trailing text is dropped; empty -> `{}`
  [A] `A/vllm/parser/mistral.py:960-975`. Call ids are NOT generated by the model: the server invents a random
  9-character alphanumeric id [A] `A/vllm/parser/mistral.py:87-100,521-524`.
- Content is additionally `.strip()`ped when tool calls are present (engine default, not overridden by the
  Mistral config) [A] `A/vllm/parser/engine/parser_engine_config.py:143-144`.
- Grammar-constrained sampling in A. When the `mistral` tool parser is active and the tokenizer supports
  grammars (Tekken, version >= 11), A asks mistral-common for a Lark grammar for EVERY Chat Completions request
  — the branch is not gated on `tools` being present — built from messages, tools, tool_choice,
  parallel_tool_calls and the response format; it becomes the sampling constraint if mistral-common returns one
  (it may return none) [A] `A/vllm/parser/mistral.py:368-459`, `A/vllm/tokenizers/mistral.py:566-579`. tool_choice
  (auto/none/required/named) is enforced only through that grammar's mode
  [A] `A/vllm/tool_parsers/mistral_tool_parser.py:38-49`, `A/docs/features/tool_calling.md:270-274`. The grammar
  text is produced inside mistral-common and is not in the repo (only fragments are asserted: a forced call has
  the rule `body: fcalls`, the free form contains `content? fcalls`
  [A] `A/tests/parser/mistral/test_tool_calls.py:2234-2265`). For a plain request — no tools, text response —
  mistral-common returns NO grammar and the request is sampled unconstrained
  [A] `A/tests/parser/mistral/test_tool_calls.py:2268-2277` (shown with a v11 tokenizer; not re-shown for v15,
  OPEN QUESTION 9). B does the same for plain text (`include_grammar = false`
  [B] `B/common/parsers/ministral3.cpp:106-108`). **[A+B]** plain-text generation is unconstrained sampling.
- Parallel calls and termination as A's fixtures write them:
  `[THINK]Two lookups.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_time[ARGS]{}</s>`
  [A] `A/rust/src/parser/src/unified/hf/fixtures/generate_differential.py:458-466`; after a complete call's JSON
  only whitespace and the next `[TOOL_CALLS]` may follow [A] `A/rust/src/parser/src/tool/mistral.rs:66-67,243-245`.
- Without `--reasoning-parser mistral` A leaves the reasoning inline in `message.content`
  [A] `A/README.md:216`: the `[THINK]`/`[/THINK]` markers are part of the generated stream, not side-channel data.
- B agrees: reasoning = optional `[THINK]` ... until `[/THINK]` or `[TOOL_CALLS]`; content until
  `[TOOL_CALLS]`; calls `[TOOL_CALLS]name[ARGS]json` repeated; preserved tokens `[THINK]`, `[/THINK]`,
  `[TOOL_CALLS]`, `[ARGS]` [B] `B/common/parsers/ministral3.cpp:51-62,75-109`. **[A+B]**
- Continuing a partial assistant message: append `[THINK]` + reasoning, and if content has started
  `[/THINK]` + content, with no EOS [B] `B/common/parsers/ministral3.cpp:64-73`.

Engine-side recipe: classify each sampled id — `EOS` stops; `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`
drive the state machine; any other special id is dropped from visible text; ids >= N_special append their
bytes to the current channel's UTF-8 buffer.

Sampling defaults recommended by A (context, not tokenizer): `temperature=1.0`, `top_p=1.0`, `min_p=0.005`
[A] `A/README.md:228`.

## 7. Where A and B differ

| topic | A (fork + mistral-common) | B (llama.cpp) | matches checkpoint |
|---|---|---|---|
| pre-split regex | pattern string from tekken.json, real Unicode categories | ASCII-only case approximation, known mismatches | A |
| BPE | rank of concatenation (tiktoken) | synthesized merge list | A (B equal except rare ties) |
| chat rendering | mistral-common v15 (not in repo) | Jinja community template | A; B is the only readable form |
| reasoning effort default | `low` (README) | `high` (template) | unknown, see OQ5 |
| reasoning effort values accepted | API: 7 values; per-model set enforced inside mistral-common (README: low/high/max) | exactly low/high/max, else error | same set for Nano |
| special tokens in user text | never matched | not matched for input parts | same |
| tool definition JSON | re-serialized by mistral-common (defaults filled, model key order) | client object verbatim | A |
| sampling constraint | mistral-common grammar requested per request when the tool parser is on; none returned for plain no-tools text (v11 test) | grammar only with tools / response format | same for plain text; with tools see OQ9 |

B itself warns that community templates "can be subject to errors" and that Mistral recommends mistral-common
for tokenization [B] `B/conversion/base.py:3170-3176`.

## 8. C++ interface sketch

```
struct Tekken {
  uint32_t n_special, vocab_size;                 // both from tekken.json; vocab_size asserted == params.json (9.3)
  std::vector<std::string> special_name;          // size n_special, fillers "<SPECIAL_i>"
  std::vector<std::string> token_bytes;           // size vocab_size - n_special, index = rank
  flat_hash_map<std::string_view, uint32_t> rank; // bytes -> rank
  enum { DIGIT_SINGLE, DIGIT_GROUP3 } digit_mode; // from config.pattern (2.3)
  uint32_t id(std::string_view special) const;    // lookup by token_str, hard error if absent
  void encode(std::string_view utf8, std::vector<uint32_t>& out) const;   // no specials, no BOS
  void decode_bytes(uint32_t id, std::string& out) const;                 // BPE ids only
};
// prompt builder emits ids per section 4; output classifier per section 6.
```

## 9. Load-time assertions (turn guesses into failures)

1. `config.pattern` is byte-identical to one of the implemented pattern strings (2.3).
2. `vocab[i].rank == i`; `base64decode(vocab[i].token_bytes) == byte(i)` for `i < 256`; all byte strings unique.
3. `V` read from `tekken.json` (the tokenizer's own vocab size, section 1.2) `== params.vocab_size (262144)`,
   `N_bpe = V - N_special >= 256`, and `len(vocab) >= N_bpe`. (Do not compute `N_bpe` from params.json: that
   would make this check vacuous.)
4. Every multi-byte token of rank >= 256 can be split into two tokens (B's converter requires this:
   "Could not find valid merge" otherwise [B] `B/gguf-py/gguf/vocab.py:947-950`).
5. `token_str` lookup succeeds for: `<s>`, `</s>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]`,
   `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]`, `[AVAILABLE_TOOLS]`, `[/AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[ARGS]`,
   `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`, `[THINK]`, `[/THINK]`; log their ids; warn if they differ from 1.3.
6. params.json image token ids (10/12/13) name `[IMG]`, `[IMG_BREAK]`, `[IMG_END]`.
7. Golden test once mistral-common >= 2.0.0rc1 is available offline: token ids for a multilingual corpus and for
   the section 5 chat must be identical.

## OPEN QUESTIONS

1. **Nano's `config.pattern`**: single-digit (`tekken`) or grouped digits (`tekken-num3`), and the exact full
   string. Checked: B only decides at conversion time from the file [B] `B/conversion/base.py:3129-3136`;
   no Nano tekken.json in either repo; A never reads the pattern itself. The exact text of the alternative that
   follows the group-of-3 alternative is only paraphrased by B.
2. **Regex engine details**: definition of `\s`, `\p{N}`, `\p{M}` and the Unicode version used by tiktoken's
   regex engine. Checked: not in either repo; B uses its own tables and has known mismatches.
3. **Exact BPE tie-breaking / whole-piece shortcut** of tiktoken. Checked: only B's merge-list port is
   readable (`vocab.py:922-980`, `llama-vocab.cpp:766-838`); A calls into mistral-common.
4. **`num_special_tokens` and the ids of `[MODEL_SETTINGS]` / `[/MODEL_SETTINGS]` for Nano**, and whether the
   ids in 1.3 hold for Nano. Checked: A's tests list the full special table only for Magistral-Small-2509 (v13,
   1000 specials, no MODEL_SETTINGS); for a v15 tokenizer (Mistral-Large-4) only `[THINK]`=34, `[/THINK]`=35,
   `</s>`=2 and (derived) 1000 specials are visible; the v15 tokenizer test (`Mistral-Small-4-119B-2603`,
   `test_mistral.py:2303-2395`) mocks the renderer and asserts no ids; a case-sensitive grep for `MODEL_SETTINGS`
   over the whole of A finds only unrelated test constants; in B it occurs only as a literal in the template.
   If these are NOT single control tokens in Nano's file, the template text would be BPE-encoded as plain text
   and the grammar of section 4 changes (B would then silently do exactly that: with `parse_special` it can
   only match strings that exist as tokens in the converted vocab — [GUESS: general llama.cpp behaviour, the
   partition code was not re-read]).
5. **Default reasoning effort and behaviour when omitted** (`low` per A README vs `high` per B template), and
   whether mistral-common v15 serializes the settings exactly as `{"reasoning_effort": "high"}` and in the
   position B uses (after tools, before the first turn). Checked: `A/README.md:229`, jinja:2-4,37;
   mistral-common is not vendored.
6. **Segment encoding in mistral-common** for multi-block contents (consecutive text chunks encoded separately
   or concatenated) and for tool JSON (key order/spacing in v15). Checked: only the v13 decode strings in
   `A/tests/tokenizers_/test_mistral.py:452,1143-1255`.
7. **Meaning of "n4-v6"** and the exact top-level schema of the Nano file (key names beyond `config.pattern`,
   `special_tokens[].{rank,token_str}`; presence of extra vocab entries beyond `N_bpe`). Checked: grep in both
   repos, no occurrence.
8. **Whether `[THINK]` blocks of earlier assistant turns should be kept or dropped in multi-turn history.**
   Both references keep them when the client sends them back (jinja:84-85, A test :2232-2254); neither states a
   policy for the client.
9. **The sampling grammar A applies when tools or a response format are present.** A requests a Lark grammar
   from mistral-common for every chat request when the `mistral` tool parser is enabled
   (`A/vllm/parser/mistral.py:433-459`); its text is generated inside mistral-common. Checked: no `.lark` file
   in the repo; tests only assert fragments (`body: fcalls`, `content? fcalls`, `%json <schema>`,
   `A/tests/parser/mistral/test_tool_calls.py:2234-2265`) and that a plain no-tools request gets no grammar
   (`:2268-2277`, v11 tokenizer — assumed, not shown, to hold for Nano's v15);
   `A/rust/src/chat/tests/grammar_replay/Mistral-Large-4-1T-A52B.txt` only holds a JSON-schema case. How the
   grammar treats `[THINK]` for v15 is not visible. Irrelevant for plain text generation.
10. **Any text normalization mistral-common applies inside chat rendering** (e.g. trimming of assistant content
   in history, re-serialization of tool-call `arguments` strings, tool-result content given as non-string).
   Checked: the v13 decode strings in `A/tests/tokenizers_/test_mistral.py:452,787,1262` show verbatim user/system
   text and `{"city": "Paris"}` arguments identical to the input string; nothing exercises trailing whitespace.
   Only matters for replayed history, not for a first-turn prompt.
11. **The exact v15 placement and presence rule of the settings block on the A side** is part of OQ5; note that
   the allowed effort set is per model (Nano low/high/max; other v15 models none/high), so the block's JSON
   value set cannot be inferred from the tokenizer version alone.

## VERIFICATION LOG

Adversarial re-read of every cited source in (A) and (B). Method: Read/Grep only; nothing in either repo was
executed, built, imported or modified. `A/` = vllm-fork, `B/` = llama.cpp (pr35025).

### Changed (the code contradicted or did not support the original text)

1. Section 2.1 — "the Rust wrapper always passes `false` for the allow-special argument" was wrong. The call is
   `encode(text, add_special_tokens, false)` (`A/rust/src/tokenizer/src/tekken.rs:40-42`), i.e. the first flag
   is BOS and is NOT always false; by every in-repo call site the two flags are (bos, eos)
   (`tekken.rs:60`, `A/vllm/tokenizers/mistral.py:400`, `A/tests/parser/mistral/test_reasoning.py:73`). There
   is no allow-special switch. The "never matched" conclusion now rests on the comment at `tekken.rs:38-39`
   and the test at `:112-123`. An implementer following the old text could have wired a BOS flag as an
   "allow specials" flag.
2. Section 1.2 and section 9 item 3 — `V = params.json vocab_size` was stated as fact and the load assertion
   `N_special + N_bpe == params.vocab_size` was circular (N_bpe was defined as V - N_special). Neither repo
   compares the tokenizer's size with params.json; B only checks token count == `tokenizer.n_words`
   (`B/conversion/base.py:3125-3127`, `B/gguf-py/gguf/vocab.py:803`). V is now the tokenizer's own size,
   equality with params.json is a [GUESS] with a real assertion.
3. Section 4.1 / section 7 — the text implied A validates effort against low/high/max. A's request check
   accepts seven values (`A/vllm/renderers/params.py:29`, `A/tests/tokenizers_/test_mistral.py:2279-2289`);
   the per-model restriction is inside mistral-common and is model-specific (other v15 models: none/high,
   `A/recipes/models/mistralai/Mistral-Small-4-119B-2603.yaml:204-206,250-251`). Also added: an omitted effort
   is not forwarded at all (`A/vllm/renderers/base.py:608-620`).
4. Section 6 — "With tools, A additionally constrains generation with a grammar (optional; not needed for
   plain text)" misdescribed the control flow: the grammar is requested for every chat request when the
   mistral tool parser is active (`A/vllm/parser/mistral.py:368-459`), and the fact that plain text ends up
   unconstrained comes from mistral-common returning no grammar
   (`A/tests/parser/mistral/test_tool_calls.py:2268-2277`, v11 tokenizer). Reworded, cited, OQ9 added.
5. Section 4 — the tag [A+B] on "past reasoning is replayed BEFORE the text" was too strong: A's test
   (`A/tests/tokenizers_/test_mistral.py:2232-2254`) only asserts the block is present. Split into [A+B]
   (block is replayed) and [B] (position).
6. Section 2.3 — B's separate custom digit pass applies to `tekken` only; `tekken-num3` keeps the digit
   alternatives inline (`B/src/llama-vocab.cpp:455-465`). Citation of the known-mismatch entry given a line
   number (`B/tests/pre-tokenizer/known-mismatches.txt:9`) and its reference tokenizer.
7. Section 3 — decode pseudocode was untagged although its U+FFFD/concatenation details are not in either
   repo; tagged [GUESS] with the observable evidence.
8. Section 2.3 — the "leftmost alternative, backtracking" reading had no stated basis; now tied to the
   `tekken -> tiktoken-rs -> fancy-regex` chain in `A/rust/Cargo.lock:4534-4550,4650-4663` and tagged [GUESS].

### Added (missing from the original)

- Section 0: Cargo.lock dependency chain; README statement that the Nano checkpoint ships no
  `tokenizer.json` / `chat_template.jinja`; extra source rows (v15 tests, renderer plumbing,
  `B/conversion/nemochonk.py:58-59`).
- Section 1.3: A-side v15 evidence (Mistral-Large-4 labelled "tekken v15" in
  `A/rust/src/chat/tests/roundtrip.rs:600-604`): `[THINK]`=34, `[/THINK]`=35, `</s>`=2, and the derived
  `N_special = 1000` (id 1046 = 1000 + '.'); byte-token ids `1000 + byte` in the v13 test.
- Section 2.1: how A's own tests assemble generated sequences (special ids inserted, text runs encoded apart).
- Section 2.3: cross-check of the A1..A7 matcher against real per-token strings in
  `A/tests/tokenizers_/test_mistral.py:1195-1254`; hints (not answers) on the digit variant.
- Section 4: A-side evidence for "no generation-prompt token"; B's part-wise tokenization
  (`B/common/jinja/runtime.h:818-839`); tool-definition key order on the A side.
- Section 6: `strip_content_whitespace_with_tools`; parallel-call fixture ending in `</s>`; Rust
  between-calls rule; prompt-contained `[THINK]` block must not affect the start state; README note that
  reasoning stays inline without the parser.
- Section 7: three new rows. Section 8: struct comment. OPEN QUESTIONS 9-11; OQ4 extended.

### Confirmed against source (no change)

- Id layout: specials occupy `[0, N_special)` with `id == rank`; BPE id = `N_special + rank`
  (`B/gguf-py/gguf/vocab.py:841-859`, `A/vllm/tokenizers/mistral.py:195-201`, `B/conversion/llava.py:61-69`);
  ranks 0..255 are the raw bytes (`B/gguf-py/gguf/vocab.py:935`, `A/rust/src/tokenizer/src/tekken.rs:86-110`).
- Special-id table for Magistral-Small-2509 (`A/tests/tokenizers_/test_mistral.py:66-92`) and every id in it.
- No normalization; BOS added by the caller, EOS never by encode (`A/vllm/tokenizers/mistral.py:400`,
  `B/conversion/base.py:3155-3156`, `B/src/llama-vocab.cpp:2664-2675`).
- Both regex variants, the substring test that selects them (`B/conversion/base.py:3129-3136`), the original
  pattern text (`B/src/llama-vocab.cpp:450-466`), and each of the A1..A7 alternatives re-derived including
  backtracking cases (`Hello| world| !`; `What| is| |2|+|2|?`; `{"|reasoning|_effort|":| "|high|"}`;
  `"\n  foo"` -> `\n`, ` `, ` foo`; group-of-3 length `((n-1) mod 3)+1`).
- BPE: whole-piece shortcut (`B/src/llama-vocab.cpp:774`), min-rank merge with leftmost tie
  (`:270-275,797-825`), B's merge list synthesized from ranks (`B/gguf-py/gguf/vocab.py:922-980`).
- Every line reference into the jinja template (2-7, 9, 12-28, 33-35, 37, 40-48, 53-70, 73-106, 109-110,
  112-113); no whitespace emitted; no `add_generation_prompt`; v15 -> this template
  (`B/conversion/mistral.py:74-75`); tojson spacing `", "` / `": "` (`B/common/jinja/value.cpp:306-326`).
- Worked example layout and rendered string; settings string exactly `{"reasoning_effort": "high"}`.
- Parser state machine (`A/vllm/parser/mistral.py:221-295`), Rust reasoning/tool parsers, B's
  `ministral3.cpp` parser; random 9-char call ids; first-JSON-value rule.
- Version pins: `mistral_common[image] >= 2.0.0rc1` (`A/requirements/common.txt:38`), test lock
  `mistral-common==1.13.0`, `tekken = "0.2.0"` (`A/rust/Cargo.toml:127`); README lines 56, 92, 216, 228, 229, 333.
- Default-effort discrepancy (A README `low` vs B template `high`) is real and unresolved.

### Not verifiable from the sources (see OPEN QUESTIONS)

Nano's `tekken.json` and mistral-common's v15 renderer are in neither repo. Everything that depends on them —
the digit variant, `N_special`, the `[MODEL_SETTINGS]` ids, A's exact settings string/position/default — is
confirmed only against B's community template, which B itself flags as possibly wrong
(`B/conversion/base.py:3170-3176`).
