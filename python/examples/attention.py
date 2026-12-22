"""Which parts of a long text the sparse-attention blocks read while the answer was written.

    python examples/attention.py FILE.txt "a question about it" [http://127.0.0.1:8080]

It counts, for every 200 tokens of the prompt, how often one of its positions was selected. These are positions that were
READ, not reasons: every block selects a fixed number of positions for every token, useful or not."""
import sys

from chonkstream import Client

client = Client(*sys.argv[3:4])
with open(sys.argv[1], encoding="utf-8") as f:
    question = f.read() + "\n\n" + sys.argv[2]
prompt = client.count_tokens(question, return_ids=True)["ids"]
answer = client.chat(question, internals=["attention"], max_tokens=200)
print(answer.text or answer.reasoning, "\n")

SIZE = 200
hits = [0] * (len(prompt) // SIZE + 1)
sparse = [t for t in answer.internals if t.attended is not None]
if not sparse:
    sys.exit("the text is too short: up to %d tokens every position is read" % answer.internals.header["attention_top_k"])
for t in sparse:
    for row in t.attended.tolist():
        for p in row:
            if p < len(prompt):
                hits[p // SIZE] += 1
for part in sorted(range(len(hits)), key=hits.__getitem__, reverse=True)[:5]:
    text = client.detokenize(prompt[part * SIZE:(part + 1) * SIZE]).replace("\n", " ")
    print("positions %6d..  %5.1f reads per position and token\n    %s..." % (part * SIZE, hits[part] / SIZE / len(sparse), text[:160]))
