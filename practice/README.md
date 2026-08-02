# practice/ — GPT-2 from scratch in NumPy

A learning workbench living on the `practice` branch of a `karpathy/llm.c` fork.
`master` stays a clean mirror of upstream; nothing here ever lands there.

**The map:** [issue #1](https://github.com/initcatcher/llm.c/issues/1) — read it first.
It holds the destination, the learning contract, and every open ticket.

## The rules

1. **llm.c is the answer key, not the source.** Try the ticket first; read
   `train_gpt2.c` after.
2. **torch never appears in `practice/`.** It is a test-only dependency, used in
   `practice/tests/` as the reference to compare against. `test_smoke.py`
   enforces this.
3. **Claude writes the failing test; you write the implementation.** Tickets
   labelled `wayfinder:task` are the exception — those are setup work.

## Setup

Already done by [ticket #2](https://github.com/initcatcher/llm.c/issues/2), but
to reproduce from scratch:

```bash
uv sync                                   # Python 3.14.6 + numpy + torch(cpu) + pytest
bash dev/download_starter_pack.sh         # ~1.3GB from HuggingFace
uv run python -m practice.setup_data      # gather it all into practice/data/
uv run pytest                             # should be green
```

## Layout

```
practice/
├── paths.py          where the data lives
├── setup_data.py     gathers the starter pack into data/
├── data/             *.bin — gitignored, ~1.3GB
└── tests/            pytest, torch-as-reference
```

## The data

| file | size | used by |
|---|---|---|
| `gpt2_124M.bin` | 498 MB | ticket 10 — pretrained weights |
| `gpt2_124M_debug_state.bin` | 549 MB | ticket 16 — the 16-gradient answer key |
| `gpt2_tokenizer.bin` | 372 KB | ticket 3 — decode |
| `tiny_shakespeare_{train,val}.bin` | 678 KB | ticket 17 — training data |
| `hellaswag_val.bin` | 3.8 MB | unused so far (see the map's fog) |
| `gpt2_124M_bf16.bin` | 249 MB | unused — fp32 throughout for now |

**Gotcha already found:** the checkpoint stores `wte` at the *padded* vocab
`Vp = 50304`, not `V = 50257`. That is 36,096 extra floats. Allocate for `Vp`
and slice to `V`, or every tensor after `wte` reads from the wrong offset.
