# Guerrilla

This project is about building a small transformer from the ground up in pure C. The code keeps the tensor math, the training loop, the backpropagation chain rule, and the validation steps visible instead of hiding them behind a framework.

## Why ?

The reason for doing it this way is simple: the point is to understand how the machine actually behaves. If you can trace the data from input to logits and from loss back to gradients, then the framework stops feeling magical.

If you are reading this because you want to build something similar, the practical path is to keep the math small, keep the memory layout simple, and verify every step against a known-good reference before adding the next layer.

## What exists right now

```
Guerrilla/
├── .github/workflows/
│   └── ci.yml
├── include/
│   ├── attention.h
│   ├── encoder.h
│   ├── motherMatrix.h
│   ├── tensor.h
│   └── threadPool.h
├── src/
│   ├── attention.c
│   ├── encoder.c
│   ├── main.c
│   ├── motherMatrix.c
│   ├── tensor.c
│   └── threadPool.c
├── training/
│   ├── attentionGrad.c / attentionGrad.h
│   ├── encoderGrad.c / encoderGrad.h
│   ├── lossFunctions.c / lossFunctions.h
│   ├── optimizer.c / optimizer.h
│   ├── tensorGrad.c / tensorGrad.h
│   └── trainLoop.c / trainLoop.h
├── tests/
│   ├── attentionTest.c
│   ├── backwardTest.c
│   ├── encoderTest.c
│   ├── tensorTest.c
│   ├── testUtils.c
│   └── tests.h
├── scripts/
│   ├── benchmark_vs_pytorch.py
│   ├── validate_adam_drift.py
│   ├── validate_against_pytorch.py
│   └── validate_text.py
├── docs/
│   ├── benchmarks.md
│   ├── contributing.md
│   └── math.md
├── benchmarks/
│   ├── adam_drift_report.txt
│   ├── speedReport.txt
│   └── validationReport.txt
├── .buildflags
├── Makefile
├── requirements.txt
└── README.md
```

## Design & Architecture

Guerrilla implements a complete Transformer Encoder stack for sequence classification without external neural network libraries. Every tensor operation, forward activation, gradient accumulation, and optimizer update is executed via explicit C functions operating on contiguous memory blocks.

For complete mathematical derivations, forward equations, and analytical gradient formulas, see [docs/math.md](docs/math.md).

```
[ Input Tensor (T x D) ]
           │
           ▼
┌─────────────────────────────────────────┐
│        N-Layer Encoder Stack            │
│  ┌───────────────────────────────────┐  │
│  │ Multi-Head Attention              │  │
│  │ Residual Add + LayerNorm          │  │
│  │ Feed-Forward Network (LeakyReLU)  │  │
│  │ Residual Add + LayerNorm          │  │
│  └───────────────────────────────────┘  │  (x N Layers)
└─────────────────────────────────────────┘
           │
           ▼
[ Mean Pooling (1 x D) ]
           │
           ▼
[ Classification Head (Linear + Softmax) ] ──► [ Class Probabilities (1 x C) ]
                                                            │
                                                            ▼
                                                    [ Cross-Entropy Loss ]   
```

### 1. High-Level Forward Pipeline

The forward pipeline transforms sequence tokens into class probabilities through $N$ stacked encoder layers:

1. **Encoder ($N$ layers)**: Multi-Head Self-Attention ($Q,K,V$, $h$ heads, scaled dot-product, $W_O$) with residual + LayerNorm.
2. **FFN**: 2-layer Feed-Forward Network with LeakyReLU ($\alpha=0.01$), followed by residual + LayerNorm.
3. **Classification**: MeanPool over $T$, project to logits, then apply Softmax.


### 2. Backpropagation Engine & Caching

Guerrilla performs exact analytical backpropagation without dynamic graph building or autograd tape allocation.

```
  [ dLoss / dLogits ] = (Probabilities - TrueClass) / BatchSize
           │
           ▼
  [ classificationHeadBackward ] ──► Gradients for classW, classB
           │
           ▼
  [ meanPoolBackward ] ────────────► Distributes dPooled across time steps
           │
           ▼
  [ encoderStackBackward ] ────────► Loops backward: Layer N-1 down to Layer 0
           │
           ├── Re-runs the layer forward once, caching Q, K, V, attention probabilities and FFN activations
           ├── layerNormBackward (computes analytical dLN wrt mean & variance)
           ├── leakyReluBackward & addBiasBackward (updates W2, B2, W1, B1 grads)
           ├── layerNormBackward (Sub-layer 1)
           ├── multiplyBackwardB & multiplyBackwardAData (updates W_O grad)
           └── singleHeadAttentionBackward (computes dQ, dK, dV & updates W_Q, W_K, W_V grads)
```

For step-by-step mathematical proofs and derivative formulas, refer to [docs/math.md](docs/math.md).

### 3. Training Loop & Optimizers

The training loop (`trainSgd` / `trainAdam`) operates in 4 steps per iteration:

1. **Zero Gradients:** `zeroTransformerGrad()` resets all parameter `.grad` buffers to `0.0f`.
2. **Forward & Loss:** Computes predictions and cross-entropy loss $L = -\ln(\hat{y}_{\text{true}})$.
3. **Backpropagation:** Executes backward functions to populate `.grad` across all parameter matrices.
4. **Parameter Update:** Updates parameter buffers (`.data`) using **SGD** or **Adam** (with first/second moment tracking $m_t, v_t$ and bias correction).

### 4. Memory: motherMatrix

All tensors, caches and model structs come from one arena (`src/motherMatrix.c`) allocated with a single `malloc` at startup. Blocks are 64-byte aligned (one cache line, NEON friendly), kept on a free list, and merged with their neighbours when returned. `motherMatrixReport()` prints live and peak usage so leaks show up in the test run.

### 5. Performance

- **ARM NEON kernels:** matmul uses 4x4 register blocking with `vfmaq` (four 128-bit accumulators per row block); softmax uses a vectorized polynomial `exp`. Every NEON path has a scalar fallback, selected at compile time (automatic on x86, or `-DFORCE_SCALAR`; `make validate-scalar` and `make bench-all` use it).
- **Thread pool:** `src/threadPool.c` creates its pthreads once and splits each job into equal parts, with the main thread doing part 0. Matmul tiles, both matmul backward passes, softmax (forward and backward) and attention heads (forward and backward) run in parallel. Small jobs stay on one thread, and nested jobs run on the caller, so there is no oversubscription. On macOS the pool defaults to the performance-core count (`hw.perflevel0.physicalcpu`) and asks for `QOS_CLASS_USER_INTERACTIVE`; override with `GORILLA_THREADS=N`.
- **Forward caching:** the backward pass reuses cached activations instead of recomputing them inside each sub-step.

Training step at `d_model=64`, `seq_len=1024`, `layers=6`, `heads=8` (Apple Silicon, from `benchmarks/speedReport.txt`):

| Version | Time / step | vs first measurement |
|---|---|---|
| First real-scale build (tiled scalar matmul) | 1403 ms | 1.0x |
| Scalar, current | 789 ms | 1.8x |
| NEON, 1 thread | 251 ms | 5.6x |
| NEON, 4 threads | 91 ms | 15.3x |
| PyTorch CPU, 4 threads (reference) | 69 ms | - |

At 4 threads Guerrilla is within 1.33x of PyTorch CPU on the same training step.

### 6. Validation & CI

- **C test suite** (`./guerrilla`, no Python): exits 1 on any failed check. Known values for every op, matmul, softmax and attention against slow references, a finite-difference gradient check, and a failure sweep that makes every memory borrow of a forward pass, a training step and model creation fail one by one (built with `-DMOTHER_MATRIX_FAULTS`, test builds only).
- **Out of memory never crashes**: an op returns NULL and the ops after it pass the NULL on. A training step that lost a borrow returns `NAN` and leaves the weights and the optimizer as they were.
- **Gate A** (`make validate`): one SGD step on three shapes (tiny, NEON-aligned, odd sizes) against PyTorch on identical weights. Tolerance 2e-8; worst parameter drift 1.54e-8.
- **Gate B** (`make validate-drift`): 200 Adam steps at full scale. Tolerance 1e-4; worst loss drift 2.27e-5.
- **CI** (GitHub Actions): Ubuntu x86 (scalar path) runs the C tests and Gate A. Linux ARM (NEON path) runs the C tests and both gates. Both use `GORILLA_THREADS=4` and also run an ASan + UBSan build.

## Build & Run

```bash
make
./guerrilla                     # test suite, threads = performance cores
GORILLA_THREADS=1 ./guerrilla   # force single thread

make clean
```

## Benchmarking

Guerrilla includes automated PyTorch comparison and benchmarking scripts stored under `scripts/`. For full benchmarking guidelines, see [docs/benchmarks.md](docs/benchmarks.md).

## Contributing

Welcome. If you want to learn and build a transformer in pure C, this is the right project. For detailed guidelines, see [docs/contributing.md](docs/contributing.md).

## Roadmap

**Forward pass:**
- [x] Tensor library
- [x] Single-head attention
- [x] Multi-head attention
- [x] tensorConcat = stitch head outputs back together
- [x] Feedforward block = two linear layers with leaky ReLU
- [x] Full encoder block = layernorm + attention + residual + layernorm + feedforward + residual
- [x] Stack N encoder blocks
- [x] Classification head = linear + softmax

**Backward pass and training:**
- [x] Gradient storage on every tensor
- [x] multiply backward = dA = dC x Bt, dB = At x dC
- [x] add, scale, ReLU, and leaky ReLU backward
- [x] softmax backward
- [x] layernorm backward
- [x] single-head attention backward = chain rule through all four steps
- [x] Cross-entropy loss
- [x] SGD optimizer
- [x] Adam optimizer
- [x] Training loop = forward, loss, backward, update

**Validation:**
- [x] Train the same architecture in PyTorch
- [x] Compare accuracy between C model and PyTorch model
- [x] The C model should get close. If it does not, something is wrong with the math.

**Optimization:**
- [x] Cache-friendly matmul via loop reordering
- [x] SIMD with ARM NEON intrinsics
- [x] Benchmark against PyTorch CPU training step
- [x] Single-allocation memory arena (motherMatrix)
- [x] Cache forward activations for the backward pass
- [x] Persistent thread pool (matmul, softmax, attention heads)
- [x] CI on x86 (scalar) and Linux ARM (NEON) with sanitizers

## Experimental

**Note:** This section is under active development and may change or be removed without notice.

The goal is a tiny GPT that learns from a plain text file, then writes its own text. Every byte is a token, so it needs no tokenizer and no labels.

**Model setup:**
- [ ] Seeded random weights
- [ ] `classes` in `ModelConfig`, and bad configs return NULL

**Letters in:**
- [ ] Embedding table = 256 rows, one per byte
- [ ] Fixed sine/cosine positions
- [ ] Embedding backward

**Predict the next letter:**
- [ ] Causal mask = a letter never sees the letters after it
- [ ] Cross-entropy with one target per row

**Train on a text file:**
- [ ] Training program = random 128-letter windows, last 10% of the file kept for testing

**Save, load, write:**
- [ ] Weights file
- [ ] Write text from a prompt

**Validation:**
- [ ] Text gates against PyTorch (`make validate-text`, needs `apps/textGate.c`)

---

*"Infinite Freedom Begins Where Abstractions End"*