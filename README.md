# Guerrilla

A small transformer encoder written from scratch in C. The forward pass, every gradient, SGD and Adam are plain C functions, with no machine learning library and no autograd.

The point was to understand how the machine actually behaves. If you can trace the data from input to logits and from loss back to gradients, then the framework stops feeling magical.

## How it works

The input is a sequence: `seqLen` rows with `dModel` numbers each. The output is a probability for each of 2 classes. The model learns from one example at a time.

### One training step

`trainSgd` and `trainAdam` in [training/trainLoop.c](training/trainLoop.c) call these functions, in this order:

```
 [ zeroTransformerGrad ] ───────────────► every gradient back to 0
         
         Forward 
            │
            ▼

 [ encoderLayerForwardCache ] ──────────► attention + feed-forward, once per layer, keeps its results
            │
            ▼
       [ meanPool ] ────────────────────► the mean of all rows: one row is left
            │
            ▼
 [ classificationHead ] ────────────────► linear + softmax: 2 probabilities
            │
            ▼
 [ crossEntropyLoss ] ──────────────────► the loss: how wrong the answer is

         Backward
            │
            ▼

 [ crossEntropyBackward ] ──────────────► probabilities - right answer
            │
            ▼
 [ classificationHeadBackward ] ────────► gradients of classW and classB
            │
            ▼
 [ meanPoolBackward ] ──────────────────► shares the gradient out to all rows
            │
            ▼
 [ encoderStackBackwardCache ] ─────────► last layer to first, gradients of all their weights

          Update
            │
            ▼

 [ sgdTransformer / adamTransformer ] ──► moves every weight
```

If memory runs out on the way, the step returns `NAN` and leaves the weights as they were.

The shortest complete example is `trainingLearns` in [tests/backwardTest.c](tests/backwardTest.c): it makes a model, gives it random weights and trains it for 200 Adam steps.

### Inside one encoder layer

Forward goes from step 1 to 6, backward from 6 to 1.

| | Forward | Backward |
|---|---|---|
| 1 | `Q, K, V = input x W_Q, W_K, W_V` | gradients of `W_Q`, `W_K`, `W_V`, then on to the layer before |
| 2 | each head: `softmax(Q x Kᵀ / √dk) x V` | back through each head to its `Q`, `K`, `V` |
| 3 | join the heads, `x W_O` | gradient of `W_O` |
| 4 | add the input, layer norm | back through the layer norm, then to the input and to attention |
| 5 | feed-forward: `x W1 + B1`, leaky ReLU, `x W2 + B2` | gradients of `B2`, `W2`, `B1`, `W1` |
| 6 | add the result of step 4, layer norm | back through the layer norm, then to step 4 and to the feed-forward |

The formulas are in [docs/math.md](docs/math.md).

### Optimizers

- **SGD:** `w = w - lr * g`
- **Adam:** keeps two running averages for every weight, one of the gradient (`m`) and one of its square (`v`), and corrects both for starting at 0. Then `w = w - lr * m / (√v + 1e-8)`. beta1 is 0.9 and beta2 is 0.999.

### Memory

`motherMatrix` takes one block of memory at the start. Every weight, gradient and temporary result is borrowed from it and given back. The forward pass keeps its results for the backward pass, so a full-size step (1024 rows of 64 numbers, 6 layers, 8 heads) needs about 250 MB on 1 thread and 320 MB on 4.

**Low-memory version:** the [low-memory](https://github.com/ezzeldins/Gorilla/tree/low-memory) branch keeps only the input of each layer and computes the rest again on the way back. It needs 71 MB instead of 249 MB and gives exactly the same numbers, but a step is about 40% slower (both on 1 thread). That branch is older than the threads and the last cleanup, so it still has to catch up with `main`.

## Build and run

You need `make` and `gcc` (on a Mac: the Xcode command line tools).

```bash
make
./guerrilla     # the C tests, exits with 1 if one fails
make sanitize   # the same tests with the address and undefined behavior sanitizers
```

The tests are the only program. There's no app and no trained model.

The checks against PyTorch are optional:

```bash
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.txt

make validate         # one SGD step on three small models, compares every gradient
make validate-drift   # 200 Adam steps on the full-size model, compares the loss of every step
make bench            # time of one training step
```

Each one prints its results and saves them in `benchmarks/`, in place of the last ones. Add `ARGS=--scalar` to run without NEON, and `GORILLA_THREADS=1` to change the number of threads. GitHub Actions runs the tests on x86 (without NEON) and on ARM (with NEON).

## Speed

One training step on an Apple M3 MacBook Air, with 1024 rows of 64 numbers, 6 layers and 8 heads:

| Model | 1 thread | 4 threads |
|---|---|---|
| Guerrilla, without NEON | 789 ms | 235 ms |
| Guerrilla, with NEON | 253 ms | 93 ms |
| PyTorch 2.16 on the CPU | 116 ms | 66 ms |

The first version at this size took 1403 ms.

- **NEON:** on ARM, matrix multiply and softmax work on 4 numbers at once.
- **Threads:** 4 at most. On a Mac it starts one for each performance core and asks macOS to keep them there: on the M3, 95% or more of the work ran on performance cores. On Linux it uses 1 thread unless you set `GORILLA_THREADS`.

The numbers come from `benchmarks/speedReport.txt` and move by about 10% between runs. It's one model on one machine, not a general claim about C and PyTorch.

## Limits

- It never trained on real data, only on one or two made-up inputs, so there's no accuracy to report.
- There are no position encodings: the model can't see the order of its input rows.
- It takes one example at a time and always has 2 classes.
- There's no random start for the weights. `transformerCreate` makes all the weight matrices, but the tests and scripts put the first numbers in them.
- Weights can't be saved or loaded.

---

*"Infinite Freedom Begins Where Abstractions End"*
