# Day 41 — What is a model file? Weights, architecture, `state_dict`, pickle risks, safetensors

> **Month 3 · Week 9 · Session 41 of 120** · ~2 hours
> **Prerequisites:** Day 20 (the model card and registry you built), Days 16–17 (MLflow); Month 2 if you want to substitute your own network
> **You will leave with:** a clear picture of what is physically inside a trained model file, a demonstration (with a harmless payload) that loading a pickle can run arbitrary code, and a safe weights-only round trip with **safetensors**.

## Learning objectives

- **Explain** what a model file contains (weights, architecture, preprocessing, metadata) and which of those a given format actually stores.
- **Inspect** a PyTorch `state_dict` and a `torch.save` archive without loading the model.
- **Demonstrate** why unpickling untrusted data is arbitrary code execution, and which loaders block it (`weights_only=True`) and which do not (`weights_only=False`, `joblib.load`).
- **Read** a `.safetensors` file by hand (an 8-byte length, a JSON header, raw bytes) and say why it cannot carry code.
- **Choose** a storage format for a given consumer: your own training code, a registry, a partner, a public hub.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions |
| 0:10–0:50 | Learn | Weights vs architecture vs pipeline, `state_dict`, pickle, the code-execution risk, safetensors |
| 0:50–1:45 | Build | Open a checkpoint, run a harmless payload, convert to safetensors, parse the header |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 20 your model card said the model is loaded with `mlflow.pyfunc.load_model("models:/build-failure-predictor@champion")`. What had to be present on the machine that calls this, beyond the bytes in the registry?
2. The registry stores a model version and an alias. What is the analogy to a container registry, and where does the analogy stop?
3. You are handed `model.pkl` by a colleague at another company. What do you check before running `pickle.load`?

<details>
<summary>Answers</summary>

1. The same Python environment the model was trained with, or at least compatible versions of scikit-learn, pandas and numpy. MLflow records them in `requirements.txt` and `conda.yaml` next to the model, but it does not install them for you. A scikit-learn pipeline is a pickled Python object graph, so the classes it references must be importable.
2. A version is an immutable image digest; an alias such as `champion` is a movable tag. The analogy stops at *what is inside*: a container image is a filesystem plus a manifest that a runtime executes in a sandbox. A pickled model is a program that your own Python process executes with your own privileges.
3. Ideally nothing: you should not load it. The honest answer is that there is no reliable check short of not unpickling it (scanners help but can be evaded). Ask for a different format, or load it inside a throwaway sandbox with no credentials and no network. That is today's topic.

</details>

## Learn (40 min)

### Four things people mean by "the model"

When someone says "send me the model" they may mean any of these, and different file formats store different subsets:

| Layer | What it is | Example |
| --- | --- | --- |
| **Weights** (parameters) | The numbers learned in training: arrays of floats. For a neural network these are the entries of each layer's matrices and bias vectors. | `net.0.weight`, a 64 × 40 matrix |
| **Architecture** | How the weights are connected: layer types, sizes, activation functions, the order of operations. | "Linear(40→64), ReLU, Linear(64→32), …" |
| **Preprocessing** | Everything between raw input and the network: one-hot encoding, scaling, tokenisation. Weights trained on scaled inputs are useless on unscaled ones. | the scikit-learn `ColumnTransformer` |
| **Metadata** | Version, training data, feature names, license, metrics. | MLflow's `MLmodel` file, a model card |

The infrastructure analogy is a compiled binary versus its config: weights are like the data segment, the architecture is the code, and preprocessing is the argument parser. The analogy breaks in an important way. A real binary's code is fixed machine instructions that an operating system loads under defined rules. A "model file" is often a *serialised Python object*, and loading it runs Python.

### PyTorch: the `state_dict` is the weights, nothing else

A PyTorch network is a Python class (`torch.nn.Module`) that owns named tensors. `model.state_dict()` returns an ordered dictionary from parameter name to tensor. In this month's lab the network has three linear layers (`net.0`, `net.3`, `net.6`; the ReLU and dropout layers in between have no parameters, so they never appear):

```text
name            shape       dtype     params   bytes
net.0.weight    (64, 40)    float32     2560   10240
net.0.bias      (64,)       float32       64     256
net.3.weight    (32, 64)    float32     2048    8192
...
total parameters: 4,737  (18,948 bytes as float32)
```

Where does 40 come from? It is the width after preprocessing: 24 one-hot columns for the four categorical features plus 16 numeric ones. Change the preprocessing and the first matrix no longer fits. That is why *preprocessing is part of the model*.

The recommended PyTorch pattern is to **save the `state_dict`, not the whole module**, and to rebuild the architecture from code when loading:

```python
torch.save(model.state_dict(), "mlp.pt")                 # weights only
model = FailureMLP(in_features=40)                        # architecture comes from *your* code
model.load_state_dict(torch.load("mlp.pt", weights_only=True))
model.eval()                                              # inference mode (dropout off, etc.)
```

`torch.save(model)` (the whole object) also works but pickles the class by *name*, so it breaks if you move or rename the file that defines the class, and it forces the loader to execute whatever that name resolves to.

For scikit-learn the story is simpler and worse: a fitted `Pipeline` has no separate "weights" file. The standard approach (`joblib.dump`, or MLflow's default scikit-learn flavour, which uses `cloudpickle`) serialises the *entire fitted object graph* with Python's `pickle` protocol.

### What a `.pt` file physically is

Since PyTorch 1.6, `torch.save` writes a **zip archive**. In the lab, the 21,669-byte `mlp.pt` contains:

```text
mlp/data.pkl                     739 bytes     <- a pickle: names and shapes, points at the raw arrays
mlp/data/0 … data/5          10240 … 4 bytes   <- the six tensors as raw little-endian floats
mlp/version, .format_version, byteorder, …
```

The tensor data is just raw bytes; the structure around it is a **pickle**. That 739-byte `data.pkl` is where the risk lives.

### Pickle is a tiny program, not a data format

Python's `pickle` module serialises an object by emitting **opcodes** for a small stack machine. To rebuild an object, the loader runs them. Two opcodes matter for security: one that imports any callable by name (`GLOBAL` / `STACK_GLOBAL`), and `REDUCE`, which calls it with arguments. Any class can control what is emitted for its instances by defining `__reduce__`, which returns "a callable and arguments to call it with".

That is the whole attack. A malicious file says: import `os.system`, call it with this string. Nothing needs to be "exploited"; the loader does exactly what pickle was designed to do. The Python documentation warns that **it is possible to construct malicious pickle data that executes arbitrary code during unpickling, and that you should never unpickle data from an untrusted source**.

To an infrastructure engineer this is the equivalent of `curl | bash`, except the "script" arrives disguised as a data file, in a format everyone in ML calls "a checkpoint". Treat it with the supply-chain rules you apply to container images:

| Where the risk bites | Why |
| --- | --- |
| Downloading a checkpoint from a public hub | The publisher is not you; the model's popularity is not an audit |
| A "model" attached to a pull request, notebook or ticket | Reviewers see a binary blob |
| Your own CI loading a model produced by a fork's training job | Code from an untrusted author runs with your CI's token |
| Loading a model inside your inference server | It runs with the server's credentials and network access |
| MLflow model registry shared across teams | Anyone with write access to a registered model can run code on whoever loads it |

### Mitigations, ranked

1. **Use a format that cannot carry code** for anything that crosses a trust boundary: `safetensors` for weights, ONNX for graphs (Day 42). They contain data and a declarative graph, not callable references.
2. **`torch.load(..., weights_only=True)`.** The loader swaps in a restricted unpickler that only allows tensors, primitive containers and a short allow-list of types. PyTorch made this the default in 2.6; in our lab it raises `UnpicklingError` on a poisoned checkpoint and does *not* run the payload. To allow extra types you opt in explicitly with `torch.serialization.add_safe_globals`. It is a strong mitigation for tensor checkpoints, but it is an allow-list inside a format that was not designed for it: you still need to keep PyTorch up to date.
3. **Scan before loading.** Tools such as `picklescan` (used by Hugging Face's Hub) read the opcode stream without executing it and flag suspicious imports. The lab's `pickle_imports` function does the same in 20 lines. Scanners are a filter, not a guarantee: they work from a deny-list, and there is a long history of bypasses.
4. **Sandbox the loader.** A container with no credentials, no network and a read-only filesystem is the right place to open anything you cannot avoid opening. This is the answer an infrastructure engineer will reach for first, and it is a good one.
5. **Sign and verify** what you produce, so you load only what *your* pipeline built (Day 45).

`joblib.load`, `pickle.load`, `torch.load(weights_only=False)`, `cloudpickle.loads` and MLflow's `mlflow.sklearn.load_model` all execute pickled code. The last one deserves emphasis because it feels safe: it calls `pickle`/`cloudpickle` on whatever sits in the artifact store.

### safetensors: no code, by construction

**safetensors** is a file format created by Hugging Face for exactly this problem. A file is:

```text
[ 8 bytes: little-endian unsigned integer N ]
[ N bytes: JSON header: {"tensor name": {"dtype": "F32", "shape": [64, 40], "data_offsets": [256, 10496]}, ..., "__metadata__": {...}} ]
[ raw tensor bytes, back to back ]
```

There is nothing to execute: no imports, no callables. The header says where each tensor's bytes live, and the loader reads them (the specification bounds the header size so it cannot be made absurdly large). Properties that follow from this layout:

- **Safe to parse** from untrusted sources (you still have to trust the *numbers*, but not the *file*).
- **Lazy and zero-copy loading.** Tensors can be memory-mapped and read one at a time by offset, so a process can load only the layers it needs; this matters for multi-gigabyte language models and for sharding across GPUs.
- **Fast and portable.** No Python object graph; other languages can read it with a few lines of JSON parsing. The `__metadata__` map holds string-to-string pairs.

Limitations: it stores **tensors only**. There is no architecture, no preprocessing, no optimiser state beyond what you flatten into tensors. You still need the code that defines the network. That is a feature (the file is data), but it means safetensors alone is a *weights* format, not a deployable model.

### Choosing a format

| Consumer | Format | Contains | Executes code on load? |
| --- | --- | --- | --- |
| Your own PyTorch training code, resuming a run | `torch.save` of a dict with `state_dict` + optimiser (loaded with `weights_only=True`) | weights + optimiser state | Restricted unpickler |
| Sharing weights (hub, partner, registry) | **safetensors** | weights only | No |
| Running in a different runtime or language, no Python | **ONNX** (Day 42) | graph + weights | No (declarative operators) |
| scikit-learn pipeline in your own trusted environment | `joblib` / MLflow flavour | everything | **Yes** (pickle) |
| scikit-learn pipeline that must cross a trust boundary | convert to ONNX (Day 42) | graph + weights | No |
| Large language models for CPU/edge | GGUF (Month 4 and Month 6) | weights + metadata + tokenizer | No |

> **In production:** make "how was this artifact built, and can it run code when opened?" part of your standard review. Treat model registries like package registries: restrict who can write, pin versions by hash, and load in least-privilege sandboxes.

## Build (55 min)

You will run [`labs/week_09/day_041_model_files.py`](../../../labs/week_09/day_041_model_files.py) in pieces. It trains the Month 3 reference network on the Month 1 build-failure dataset and then performs every step below. If you built a model in Month 2, you can substitute it: the script only needs a `torch.nn.Module` and a way to build its input tensors.

The helpers live in [`model_files.py`](../../../labs/week_09/model_files.py) and the shared network and features in [`servable.py`](../../../labs/week_09/servable.py) and [`features.py`](../../../labs/week_09/features.py). The Month 3 network is a small multi-layer perceptron (MLP) over the same CI-run features as Month 1. It will *not* beat logistic regression by much (the data is generated additively), which is fine: this month is about shipping, not accuracy.

Set up and run the whole script once:

```bash
cd ml-lab    # or the workshop repo root
export MLFLOW_DISABLE_AGENT_HINT=1
uv run python labs/week_09/day_041_model_files.py
```

### Step 1 — Read a `state_dict` (10 min)

The first block prints the table shown above. Check the arithmetic yourself: `64×40 + 64 + 32×64 + 32 + 1×32 + 1 = 4,737`. Float32 uses 4 bytes, so the weights occupy 18,948 bytes. The `.pt` file is larger (21,669 bytes) because of the zip container and pickle.

### Step 2 — Look inside a `.pt` without loading it (10 min)

The script opens the checkpoint as a plain zip and runs `pickle_imports` on `data.pkl`:

```text
imports in data.pkl: ['collections.OrderedDict', 'torch._utils._rebuild_tensor_v2', 'torch.FloatStorage']
```

Those are the *only* callables a benign tensor checkpoint imports. `_rebuild_tensor_v2` rebuilds a tensor from a storage and a shape. This list is what a pickle scanner checks. The script then rebuilds the network from code, loads the weights with `weights_only=True`, and confirms that the predictions are identical to the original model's (`True`).

### Step 3 — Run a harmless payload (15 min)

`HarmlessPayload` defines `__reduce__` so that unpickling calls `pathlib.Path.write_text` on a marker file in `labs/week_09/output/day41/`. A real attacker would call `os.system` or `subprocess.Popen` instead; the mechanism is identical.

```text
what this pickle would import: ['pathlib.Path.write_text', 'pathlib.PosixPath']
marker exists before loading: False
marker exists after pickle.loads: True
content: this file was written while *loading* a pickle
```

Nothing called a method on the loaded object. The file was written *during* `pickle.loads`. Now the more realistic case: a poisoned **checkpoint**, real weights plus one extra object inside the dictionary.

```text
weights_only=True refused: UnpicklingError - Weights only load failed. This file can still be loaded, ...
marker exists after weights_only=True: False
marker exists after weights_only=False: True
marker exists after joblib.load: True
```

So `weights_only=True` stops the payload, `weights_only=False` runs it, and `joblib.load` (which scikit-learn pipelines use) runs it. Read the `UnpicklingError` message in full: it tells you how to opt in for extra types and warns you not to unless you trust the source.

> **Do this safely:** never swap `HarmlessPayload` for a real command. The point is demonstrated by a marker file. Run these experiments only on files you created.

### Step 4 — Save safetensors and parse it by hand (15 min)

```text
mlp.safetensors: 19,468 bytes  (.pt was 21,669)
header is 512 bytes of JSON; metadata = {'task': 'build-failure', 'format': 'pt', 'framework': 'torch'}
  net.0.bias      F32  [64]        offsets [0, 256]
  net.0.weight    F32  [64, 40]    offsets [256, 10496]
  ...
round trip exact: True
lazily loaded net.0.bias: (64,) | keys: 6
save_file refused a non-tensor: ValueError
```

Check three things. The file size is `8 + 512 + 18,948 = 19,468` bytes: header plus raw weights, nothing else. The offsets are contiguous: each tensor starts where the previous one ends. And `save_file` refuses a non-tensor value: there is *no way to put the payload in*.

Open the file in a hex viewer (`xxd labs/week_09/output/day41/mlp.safetensors | head`) and find the `{"` where the JSON starts after the 8-byte length.

### Step 5 — Compare load times (5 min)

```text
torch.load(weights_only=True): 0.99 ms
safetensors load_file:         0.22 ms
```

For a 19 KB model this is irrelevant (and your numbers will vary). The difference is real at scale, because safetensors memory-maps the file instead of unpickling it.

### Step 6 — Pickle scanning versus sandboxing (10 min, thinking)

`pickle_imports` only reports what the file imports. Write down (in your journal) one way an attacker could hide behind an allowed name. For example: `pathlib.Path.write_text` looked harmless to us, yet could overwrite `~/.bashrc`. Then sketch the Kubernetes pod spec you would use to "open untrusted artifacts": `runAsNonRoot`, `readOnlyRootFilesystem`, `automountServiceAccountToken: false`, a `NetworkPolicy` that denies egress, and resource limits.

## Reflect (15 min)

### Check your understanding

1. A colleague says "it's just a `.pt` file, it's weights". What are the two things to check before agreeing, and how would you check each without loading it?
2. Why is saving the `state_dict` recommended over saving the whole `nn.Module`, from both a robustness and a security viewpoint?
3. `torch.load(path, weights_only=True)` succeeds on a downloaded checkpoint. Does that prove the file is trustworthy? What *does* it prove?
4. Your MLflow registry hosts scikit-learn models and any data scientist can register a new version. What attack does that enable, and which two controls reduce it?
5. Why can safetensors be loaded lazily and memory-mapped, while a pickle cannot?
6. A teammate proposes scanning every uploaded model with `picklescan` and then loading with `pickle.load`. What would you say?

<details>
<summary>Answers</summary>

1. (a) Is it a zip containing a `data.pkl`, and what does that pickle import? Inspect with `zipfile` and an opcode scanner such as `pickle_imports`. Only tensor-rebuild functions should appear. (b) Whether it was meant to be a `state_dict` or a whole module: look at the keys of the loaded dictionary under `weights_only=True`.
2. Robustness: a whole-module pickle records the class's *module path*, so refactors break old checkpoints; a `state_dict` depends only on parameter names and shapes. Security: a whole-module pickle needs the full unrestricted unpickler (`weights_only=False`); a `state_dict` of tensors loads under the restricted one.
3. No. It proves the file contained only allow-listed types, so *no code ran during load*. The weights themselves could still be wrong, backdoored or poisoned. File safety is not model trustworthiness. Provenance (signing, Day 45) and evaluation (Week 11) address that.
4. A user with write access registers a model whose pickle contains a payload, and it runs on whoever loads it: a CI job, an inference pod. Controls: restrict registry write access (and promotion to the `champion` alias) to a pipeline identity, and load in a sandbox or with credentials that have no blast radius. Converting to ONNX at the boundary is a third.
5. A safetensors file is a flat byte layout with an explicit offset table, so any tensor can be read by seeking. A pickle is a *sequence of instructions* that must be executed in order to produce the objects, so there is nothing to seek into.
6. Scanning is a useful filter and a poor guarantee: scanners are deny-lists applied to a format that can express arbitrary programs, and bypasses exist. Change the format (safetensors/ONNX), or sandbox the load; do not rely on the scanner alone.

</details>

### Journal prompt

In `ml-lab/journal/day-041.md`: *"List every place in my current organisation where a file is deserialised by a process with credentials (models, config, caches, build artifacts). For each, what format is it, who can write it, and what could the loader reach?"*

### Study with NotebookLM

Add to your Week 9 notebook:

- this session file,
- [`model_files.py`](../../../labs/week_09/model_files.py) and [`day_041_model_files.py`](../../../labs/week_09/day_041_model_files.py) (upload the files),
- the Python [`pickle` documentation](https://docs.python.org/3/library/pickle.html), the PyTorch [serialization notes](https://docs.pytorch.org/docs/stable/notes/serialization.html) and the [safetensors documentation](https://huggingface.co/docs/safetensors/index) (as URLs).

Prompts to run:

1. "Explain the pickle `REDUCE` opcode to an infrastructure engineer using a container-runtime analogy, and say where the analogy fails."
2. "Using the PyTorch serialization notes, list exactly what `weights_only=True` permits and how `add_safe_globals` changes that. What residual risks remain?"
3. "Write a one-page review checklist for 'we want to load a model from a third party', with a decision for each of: pickle, safetensors, ONNX."

## Stretch goals (optional)

- Extend `pickle_imports` into a mini-scanner with a deny-list (`os`, `subprocess`, `builtins.eval`, `socket`) and an allow-list (`torch._utils._rebuild_tensor_v2`, …). Test it against `poisoned.pt`, and then try to evade it using only an allowed import.
- Convert your Month 2 model's weights to safetensors, and load them back into a fresh instance. Do the predictions match to the last bit?
- Read the safetensors specification and write a 30-line reader in a language other than Python (Go is a good choice for you).
- Write the pod spec from Step 6 and run `uv run python` inside it on `poisoned.pt` with `weights_only=False`. Which of your controls stopped the marker from escaping?

## Further reading

- Python docs, [`pickle`: Python object serialization](https://docs.python.org/3/library/pickle.html), especially the security warning at the top.
- PyTorch docs, [Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html) (`weights_only`, safe globals).
- Hugging Face, [safetensors](https://huggingface.co/docs/safetensors/index) and the [Hub's pickle scanning](https://huggingface.co/docs/hub/security-pickle).
- [`picklescan`](https://github.com/mmaitre314/picklescan), the scanner Hugging Face uses, and its issue tracker for a history of evasions.
- Trail of Bits, [Exploiting ML models with pickle file attacks](https://blog.trailofbits.com/2024/06/11/exploiting-ml-models-with-pickle-file-attacks-part-1/) (2024).

## New terms

**Weights**, **parameters**, **architecture**, **`state_dict`**, **checkpoint**, **serialisation**, **pickle**, **`__reduce__`** / arbitrary code execution on load, **`weights_only`**, **safetensors**, **tensor**, memory-mapping (mmap), lazy loading, pickle scanner
