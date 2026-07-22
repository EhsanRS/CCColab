---
name: colab-run
description: |
  Offload GPU-heavy Python work to a Google Colab notebook via the `colab-run` CLI.
  Local environment (WSL / CPU-only) ships code to a FastAPI server running inside
  a Colab notebook, tunneled via ngrok. Uses the user's own Google Colab GPU
  runtime — no cloud credit spend.

  USE WHEN the task needs a GPU or CUDA — training/fine-tuning, `torch.cuda`,
  jax GPU, cupy, tensorflow-gpu, large tensor ops, embedding batches over
  ~10k items, similarity search over ~100k vectors, running Diffusers/
  Transformers models, running structural-biology tools (AlphaFold, ESMFold,
  ProteinMPNN, DiffDock) at inference scale — OR the user says "colab",
  "on Colab", "remote GPU", "use the GPU", "run this on the GPU".

  DO NOT USE for small CPU-friendly work, unit tests that don't need CUDA,
  or quick numeric checks — invoking the bridge for those wastes wall-clock
  and Colab session time. Also do not use if the user has already set up
  another remote-compute provider (Modal, SSH GPU box) that better fits the
  workload — this is the free-tier fallback.
license: Apache-2.0
---

# colab-run

Local CLI that ships Python work to a FastAPI server running inside a Google
Colab notebook (exposed via an ngrok tunnel). Lets a CPU-only environment
execute GPU-accelerated code against the user's own Colab runtime.

**Repo location:** the CLI lives at `./local/colab-run` in this repo, and the
Colab-side notebook code at `./colab/colab_bridge.py`. On this user's machine
the CLI is symlinked to `~/.local/bin/colab-run`; if you find that on PATH,
prefer it; otherwise invoke `./local/colab-run` directly.

## Preflight — do this first, every time

```
colab-run status
```

If it prints GPU + Python info, the bridge is live — proceed.

If it errors (connection refused, timeout, 401, DNS failure), the Colab session
is stopped or the tunnel URL has changed. Stop and tell the user:

> "The Colab bridge isn't reachable. Please open your Colab notebook, re-run
> the `colab_bridge.py` cell, and paste me the new `colab-run connect ...`
> line it prints."

Do NOT try to fix this yourself. The URL + token come from the Colab cell's
stdout; there's no way to recover them from this side.

If `status` shows `gpu: false`, the Colab runtime is CPU-only. Tell the user
to switch runtimes (Runtime → Change runtime type → T4/L4/A100) and re-paste
the new connect line.

## Commands

| Command | Purpose |
|---|---|
| `colab-run status` | health + GPU info |
| `colab-run exec "<code>"` | run code in the **persistent** kernel namespace |
| `colab-run exec @file.py` | same, but read code from a local file |
| `colab-run run script.py [args...]` | upload script, run in a **fresh subprocess** |
| `colab-run push local [remote]` | upload file to Colab workdir |
| `colab-run pull remote [local]` | download file from Colab workdir |
| `colab-run reset` | clear the persistent kernel namespace |

Colab workdir is `/content/colab_bridge_work`. All `push`/`pull` paths and all
script `cwd`s are relative to that directory.

## exec vs run — the important distinction

**`exec`**: shared Python namespace across calls. Variables, imports, and loaded
models persist between invocations. Use for iterative work:

```
colab-run exec "from transformers import AutoModel; m = AutoModel.from_pretrained('bert-base-uncased').cuda()"
colab-run exec "import torch; print(m(torch.tensor([[1,2,3]]).cuda()).last_hidden_state.shape)"
```

The second call reuses `m` — no reload cost. exec calls are serialized (one at
a time) to protect the shared namespace.

**`run`**: fresh Python subprocess per invocation. Isolated, no shared state.
Real streaming stdout (tqdm bars, C-level prints work). Use for training runs
and any script you'd normally invoke with `python script.py`:

```
colab-run push data/train.jsonl
colab-run run train.py --epochs 3 --batch-size 32
colab-run pull checkpoints/final.pt
```

Rule of thumb: **exec for exploration, run for jobs.**

## Typical workflow patterns

**Load-once-iterate (model inference):**
```
colab-run exec "import torch; from diffusers import StableDiffusionPipeline; pipe = StableDiffusionPipeline.from_pretrained('runwayml/stable-diffusion-v1-5', torch_dtype=torch.float16).to('cuda')"
colab-run exec "pipe('a cat').images[0].save('/content/colab_bridge_work/cat.png')"
colab-run pull cat.png
```

**One-shot training:**
```
colab-run push train.py
colab-run push data.csv
colab-run run train.py --data data.csv --out model.pt
colab-run pull model.pt
```

**Structural biology inference (ESMFold example):**
```
colab-run exec "import torch, esm; model = esm.pretrained.esmfold_v1().eval().cuda()"
colab-run exec "with torch.no_grad(): pdb = model.infer_pdb('MKQLEDKVEELLSKNYHLENEVARLKKLV')"
colab-run exec "open('/content/colab_bridge_work/pred.pdb','w').write(pdb)"
colab-run pull pred.pdb
```

**Quick GPU sanity check:**
```
colab-run exec "import torch; print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"
```

## Environment on Colab

Colab's Python already has torch, transformers, numpy, pandas, scikit-learn,
matplotlib. For anything else, install it inside a job:

```
colab-run exec "import subprocess; subprocess.check_call(['pip','install','-q','esm','fair-esm'])"
```

Installed packages persist for the life of the Colab session (roughly the life
of the tunnel). Reinstall after any reconnect.

## Gotchas

- **Colab session death.** Free tier disconnects after ~90 min idle or ~12 hr
  total. If it dies mid-`run`, the job is lost — no auto-resume. Warn the user
  before starting long jobs.
- **Single tunnel.** ngrok free tier = 1 tunnel per account. Can't have two
  Colab sessions bridged simultaneously.
- **Script imports.** `run` uploads only the named script. If it imports other
  local modules, `push` them first — one file at a time (no directory upload
  yet).
- **stdout buffering in exec.** `exec` mode captures only Python-level
  `sys.stdout` — C-extension prints and some progress bars won't show. If the
  user says "I can't see progress", switch to `run` mode.
- **Working directory.** Scripts run with `cwd=/content/colab_bridge_work`.
  Relative paths in the script resolve there, not to the user's local repo.
- **No parallel exec.** Concurrent `exec` calls serialize behind a lock — this
  is deliberate to keep the shared namespace sane. If you need parallelism,
  use `run` (subprocesses are independent).
- **Network grant (operon-only).** If you're running under operon/claude-science,
  outbound calls to `*.ngrok-free.dev` need an approved network grant in the
  operon web UI (*Customize → Permissions*). Without it, the CLI hangs on
  DNS or gets blocked by the sandbox.

## When results should stay in Colab

Large intermediate artifacts (model checkpoints, big datasets) don't need to
come back to WSL just to be re-uploaded next call. Leave them in
`/content/colab_bridge_work/` and reference by relative path in the next `run`
or `exec`. Only `pull` when the user actually wants the file locally.
