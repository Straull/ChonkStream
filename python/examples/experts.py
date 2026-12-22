"""Which experts wrote an answer, and where they came from.   python examples/experts.py [http://127.0.0.1:8080]

With numpy and matplotlib it also writes experts.png: how often each expert of each block was chosen."""
import sys

from chonkstream import Client

client = Client(*sys.argv[1:2])
answer = client.chat("Write a haiku about a river.", internals=["experts"], max_tokens=300)
rec = answer.internals
print(answer.text, "\n")

print("where the experts were when they were chosen:", {k: "%.1f %%" % (100 * v) for k, v in rec.tier_shares().items() if v})
counts = rec.expert_counts()
print("experts used at least once: %d of %d" % (len(counts), len(rec.header["moe_blocks"]) * rec.header["n_experts"]))
print("the most used ones (block, expert):")
for (block, expert), n in counts.most_common(8):
    print("  block %2d  expert %3d  in %d of %d tokens" % (block, expert, n, len(rec)))

try:
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    sys.exit()
ids = rec.expert_ids                                     # (tokens, blocks, experts per block)
heat = np.zeros((ids.shape[1], rec.header["n_experts"]))
for b in range(ids.shape[1]):
    heat[b] = np.bincount(ids[:, b].ravel(), minlength=heat.shape[1])
plt.figure(figsize=(12, 5))
plt.imshow(heat, aspect="auto", interpolation="nearest")
plt.xlabel("expert"); plt.ylabel("MoE block (order)"); plt.colorbar(label="tokens")
plt.savefig("experts.png", dpi=120)
print("wrote experts.png")
