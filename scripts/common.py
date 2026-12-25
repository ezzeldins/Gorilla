# shared by the three scripts: the model in PyTorch, and how to build a small C program with the library
import math
import os
import subprocess
import sys
from pathlib import Path

try:
    import torch
except Exception as exc:
    print("PyTorch is required: python3 -m pip install -r requirements.txt")
    print(f"import error: {exc}")
    sys.exit(2)


ROOT = Path(__file__).resolve().parents[1]
LAYER_NAMES = ["W_Q", "W_K", "W_V", "W_O", "W1", "W2", "B1", "B2"]

# every C program starts with this. fillTransformerPattern gives the same start weights as create_model
C_HELPERS = r"""
#include <stdio.h>
#include <stdlib.h>
#include "tensor.h"
#include "attention.h"
#include "encoder.h"
#include "optimizer.h"
#include "trainLoop.h"
#include "motherMatrix.h"

static inline ModelConfig readConfig (char **argv) { // the first arguments: seqLen dModel heads layers
    ModelConfig modelConfig = { .seqLen = atoi(argv[1]), .dModel = atoi(argv[2]), .heads = atoi(argv[3]), .layers = atoi(argv[4]) };
    modelConfig.dk = modelConfig.dModel / modelConfig.heads;
    return modelConfig;
}

static inline void fillPattern (Tensor *tensor, int seed) {
    int totalSize = tensor->rows * tensor->cols;
    for (int i = 0; i < totalSize; i++) {
        int value = (((i + 1) * seed) + seed * seed + (i % 3)) % 23;
        tensor->data[i] = ((float)value - 11.0f) * 0.02f;
    }
}

static inline void fillTransformerPattern (Transformer *transformer, ModelConfig *modelConfig) {
    for (int i = 0; i < modelConfig->layers; i++) {
        int seed = 10 + i * 20;
        fillPattern(transformer->layers[i].W_Q, seed + 1);
        fillPattern(transformer->layers[i].W_K, seed + 2);
        fillPattern(transformer->layers[i].W_V, seed + 3);
        fillPattern(transformer->layers[i].W_O, seed + 4);
        fillPattern(transformer->layers[i].W1, seed + 5);
        fillPattern(transformer->layers[i].W2, seed + 6);
        fillPattern(transformer->layers[i].B1, seed + 7);
        fillPattern(transformer->layers[i].B2, seed + 8);
    }

    fillPattern(transformer->classW, 101);
    fillPattern(transformer->classB, 102);
}
"""


def build(source, folder, scalar=False):
    """Compile C_HELPERS + source with the library, with the flags of the Makefile."""
    main_c, binary = Path(folder) / "main.c", Path(folder) / ("main_scalar" if scalar else "main")
    main_c.write_text(C_HELPERS + source)

    flags = (ROOT / ".buildflags").read_text().split() + (["-DFORCE_SCALAR"] if scalar else [])
    library = [file for folder in ("src", "training") for file in sorted((ROOT / folder).glob("*.c")) if file.name != "main.c"]
    subprocess.run([os.environ.get("CC", "gcc"), *flags, "-Iinclude", "-Itraining", main_c, *library, "-o", binary, "-lm"], cwd=ROOT, check=True)

    return binary


def run(binary, *arguments, **environment):
    return subprocess.run([str(binary), *map(str, arguments)], check=True, text=True, stdout=subprocess.PIPE,
                          env={**os.environ, **environment}).stdout


def open_report(name):
    """A print that also writes to benchmarks/<name>. The file starts empty, so a crash can't leave an old pass in it."""
    path = ROOT / "benchmarks" / name
    path.parent.mkdir(exist_ok=True)
    file = path.open("w")

    def report(line=""):
        print(line)
        print(line, file=file, flush=True)

    return report


def fill_pattern(shape, seed):
    data = []
    for i in range(math.prod(shape)):
        value = (((i + 1) * seed) + seed * seed + (i % 3)) % 23
        data.append((float(value) - 11.0) * 0.02)

    return torch.tensor(data, dtype=torch.float32).reshape(shape)


def create_model(d_model, layers):
    d_ff = d_model * 4
    shapes = [(d_model, d_model)] * 4 + [(d_model, d_ff), (d_ff, d_model), (1, d_ff), (1, d_model)] # same order as LAYER_NAMES

    model = {"classW": fill_pattern((d_model, 2), 101).requires_grad_(), "classB": fill_pattern((1, 2), 102).requires_grad_(), "layers": []}
    for i in range(layers):
        seed = 10 + i * 20
        model["layers"].append({name: fill_pattern(shape, seed + n).requires_grad_() for n, (name, shape) in enumerate(zip(LAYER_NAMES, shapes), 1)})

    return model


def parameters(model):
    return [model["classW"], model["classB"], *(weight for layer in model["layers"] for weight in layer.values())]


def layer_norm(x):
    mean = x.mean(dim=1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=1, keepdim=True)
    return (x - mean) / torch.sqrt(variance + 1e-5)


def model_loss(model, x, heads, true_class):
    dk = x.shape[1] // heads

    for layer in model["layers"]:
        Q, K, V = x @ layer["W_Q"], x @ layer["W_K"], x @ layer["W_V"]

        head_outputs = []
        for h in range(heads):
            q, k, v = Q[:, h * dk : (h + 1) * dk], K[:, h * dk : (h + 1) * dk], V[:, h * dk : (h + 1) * dk]
            scores = (q @ k.t()) * (1.0 / math.sqrt(float(dk)))
            head_outputs.append(torch.softmax(scores, dim=1) @ v)

        x = layer_norm(x + torch.cat(head_outputs, dim=1) @ layer["W_O"])

        hidden = x @ layer["W1"] + layer["B1"]
        leaky_hidden = torch.where(hidden > 0, hidden, hidden * 0.01)
        x = layer_norm(x + (leaky_hidden @ layer["W2"] + layer["B2"]))

    logits = x.mean(dim=0, keepdim=True) @ model["classW"] + model["classB"]
    probs = torch.softmax(logits, dim=1)
    return -torch.log(torch.clamp(probs[0, true_class], min=1e-7))
