import math
import os
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

try:
    import torch
except Exception as exc:
    print(f"import error: {exc}")
    sys.exit(2)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "benchmarks" / "validationReport.txt"
BUILD_FLAGS = (ROOT / ".buildflags").read_text().split()


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, check=True, text=True, capture_output=True)


def parse_c_results(output):
    results = {}

    for line in output.splitlines():
        if not line.startswith("RESULT "):
            continue

        _, name, value = line.split()
        results[name] = float(value)

    return results


def fill_pattern(shape, seed):
    total = 1
    for dim in shape:
        total *= dim

    data = []
    for i in range(total):
        value = (((i + 1) * seed) + seed * seed + (i % 3)) % 23
        data.append((float(value) - 11.0) * 0.02)

    return torch.tensor(data, dtype=torch.float32).reshape(shape)


def float32_ulp(value):
    return 2.0 ** (math.frexp(abs(value))[1] - 24) if value else 2.0 ** -149


# the loss comes after the whole forward pass, its last bits change with the CPU
LOSS_STEPS = 4

# a weight moves only lr * gradient in one step, too little to show a wrong gradient,
# so every gradient is compared too: |C - PyTorch| / |PyTorch| for the whole tensor
GRAD_TOLERANCE = 1e-4

# the C program writes the gradients in this order
GRAD_NAMES = ["classW", "classB", "W_Q", "W_K", "W_V", "W_O", "W1", "W2", "B1", "B2"]


def read_c_gradients(path, torch_grads):
    values = array("f")
    values.frombytes(path.read_bytes())
    expected = sum(torch_grads[name].numel() for name in GRAD_NAMES)
    if len(values) != expected:
        raise ValueError(f"the C model wrote {len(values)} gradient values, expected {expected}")

    grads, start = {}, 0
    for name in GRAD_NAMES:
        size = torch_grads[name].numel()
        grads[name] = torch.tensor(values[start:start + size], dtype=torch.float64)
        start += size

    return grads


def relative_error(c_grad, torch_grad):
    torch_grad = torch_grad.reshape(-1).double()
    difference, size = float((c_grad - torch_grad).norm()), float(torch_grad.norm())
    if size == 0.0:
        return 0.0 if difference == 0.0 else math.inf
    return difference / size


def layer_norm_rows(x):
    mean = x.mean(dim=1, keepdim=True)
    variance = ((x - mean) * (x - mean)).mean(dim=1, keepdim=True)
    return (x - mean) / torch.sqrt(variance + 1e-5)


# tiny = rows of 2-3 numbers, only the scalar remainder loops run
# neon = rows of 64 numbers, the NEON loops run
# odd = NEON loops and remainder loops in the same row, and dk = 6 (not a power of 2)
CONFIGS = [
    {"name": "tiny", "seq_len": 3, "d_model": 4, "heads": 2},
    {"name": "neon", "seq_len": 64, "d_model": 16, "heads": 2},
    {"name": "odd", "seq_len": 33, "d_model": 24, "heads": 4},
]


def pytorch_results(seq_len, d_model, heads):
    torch.manual_seed(0)

    dk = d_model // heads
    d_ff = d_model * 4
    true_class = 1
    lr = 0.01

    params = {
        "W_Q": fill_pattern((d_model, d_model), 11).requires_grad_(),
        "W_K": fill_pattern((d_model, d_model), 12).requires_grad_(),
        "W_V": fill_pattern((d_model, d_model), 13).requires_grad_(),
        "W_O": fill_pattern((d_model, d_model), 14).requires_grad_(),
        "W1": fill_pattern((d_model, d_ff), 15).requires_grad_(),
        "W2": fill_pattern((d_ff, d_model), 16).requires_grad_(),
        "B1": fill_pattern((1, d_ff), 17).requires_grad_(),
        "B2": fill_pattern((1, d_model), 18).requires_grad_(),
        "classW": fill_pattern((d_model, 2), 101).requires_grad_(),
        "classB": fill_pattern((1, 2), 102).requires_grad_(),
    }

    x = fill_pattern((seq_len, d_model), 3)

    Q = x @ params["W_Q"]
    K = x @ params["W_K"]
    V = x @ params["W_V"]

    head_outputs = []
    d_head = d_model // heads
    for h in range(heads):
        col_start = h * d_head
        col_end = col_start + d_head

        q = Q[:, col_start:col_end]
        k = K[:, col_start:col_end]
        v = V[:, col_start:col_end]

        scores = (q @ k.t()) * (1.0 / math.sqrt(float(dk)))
        softed = torch.softmax(scores, dim=1)
        head_outputs.append(softed @ v)

    concatenated = torch.cat(head_outputs, dim=1)
    attention_out = concatenated @ params["W_O"]
    first_residual = x + attention_out
    hidden_x = layer_norm_rows(first_residual)

    theta = hidden_x @ params["W1"]
    hidden = theta + params["B1"]
    leaky_hidden = torch.where(hidden > 0, hidden, hidden * 0.01)
    beta = leaky_hidden @ params["W2"]
    ffn_out = beta + params["B2"]
    second_residual = hidden_x + ffn_out
    encoded = layer_norm_rows(second_residual)

    pooled = encoded.mean(dim=0, keepdim=True)
    logits = pooled @ params["classW"] + params["classB"]
    probs = torch.softmax(logits, dim=1)
    loss = -torch.log(torch.clamp(probs[0, true_class], min=1e-7))
    loss.backward()
    grads = {name: param.grad.clone() for name, param in params.items()}

    with torch.no_grad():
        for param in params.values():
            param -= lr * param.grad

    results = {}
    with torch.no_grad():
        results["loss"] = float(loss)
        results["classW0"] = float(params["classW"][0, 0])
        results["classW3"] = float(params["classW"].reshape(-1)[3])
        results["classB0"] = float(params["classB"][0, 0])
        results["classB1"] = float(params["classB"][0, 1])
        results["WQ0"] = float(params["W_Q"].reshape(-1)[0])
        results["WK1"] = float(params["W_K"].reshape(-1)[1])
        results["WV2"] = float(params["W_V"].reshape(-1)[2])
        results["WO3"] = float(params["W_O"].reshape(-1)[3])
        results["W10"] = float(params["W1"].reshape(-1)[0])
        results["W20"] = float(params["W2"].reshape(-1)[0])
        results["B10"] = float(params["B1"].reshape(-1)[0])
        results["B20"] = float(params["B2"].reshape(-1)[0])

    return results, grads


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        validator_src = tmp_path / "validate_training.c"
        validator_bin = tmp_path / "validate_training"

        validator_src.write_text("""\
#include <stdio.h>
#include <stdlib.h>
#include "tensor.h"
#include "attention.h"
#include "encoder.h"
#include "trainLoop.h"
#include "motherMatrix.h"

static void fillPattern (Tensor *tensor, int seed) {
    int totalSize = tensor->rows * tensor->cols;

    for (int i = 0; i < totalSize; i++) {
        int value = (((i + 1) * seed) + seed * seed + (i % 3)) % 23;
        tensor->data[i] = ((float)value - 11.0f) * 0.02f;
    }
}

static void fillTransformerPattern (Transformer *transformer, ModelConfig *modelConfig) {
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

static int writeGradients (const char *path, Transformer *transformer) {
    EncoderLayer *layer = &transformer->layers[0];
    Tensor *all[] = { transformer->classW, transformer->classB, layer->W_Q, layer->W_K, layer->W_V, layer->W_O,
                      layer->W1, layer->W2, layer->B1, layer->B2 }; // same order as GRAD_NAMES
    FILE *file = fopen(path, "wb");
    if (!file) return 0;

    int ok = 1;
    for (int i = 0; i < 10; i++) {
        size_t size = (size_t)all[i]->rows * all[i]->cols;
        ok = ok && all[i]->grad && fwrite(all[i]->grad, sizeof(float), size, file) == size;
    }
    return fclose(file) == 0 && ok;
}

int main (int argc, char **argv) {
    if (argc != 5) return 1;

    ModelConfig modelConfig = {
        .seqLen = atoi(argv[1]),
        .dModel = atoi(argv[2]),
        .heads = atoi(argv[3]),
        .layers = 1
    };
    modelConfig.dk = modelConfig.dModel / modelConfig.heads;

    if (!motherMatrixCreate((size_t)64 << 20)) return 1; // memory for the whole program

    Tensor *input = tensorCreate(modelConfig.seqLen, modelConfig.dModel);
    Transformer *transformer = transformerCreate(&modelConfig);

    fillPattern(input, 3);
    fillTransformerPattern(transformer, &modelConfig);

    float loss = trainSgd(transformer, input, 1, &modelConfig, 0.01f);
    if (!writeGradients(argv[4], transformer)) return 1; // the step keeps its gradients until the next one

    printf("RESULT loss %.9f\\n", loss);
    printf("RESULT classW0 %.9f\\n", transformer->classW->data[0]);
    printf("RESULT classW3 %.9f\\n", transformer->classW->data[3]);
    printf("RESULT classB0 %.9f\\n", transformer->classB->data[0]);
    printf("RESULT classB1 %.9f\\n", transformer->classB->data[1]);
    printf("RESULT WQ0 %.9f\\n", transformer->layers[0].W_Q->data[0]);
    printf("RESULT WK1 %.9f\\n", transformer->layers[0].W_K->data[1]);
    printf("RESULT WV2 %.9f\\n", transformer->layers[0].W_V->data[2]);
    printf("RESULT WO3 %.9f\\n", transformer->layers[0].W_O->data[3]);
    printf("RESULT W10 %.9f\\n", transformer->layers[0].W1->data[0]);
    printf("RESULT W20 %.9f\\n", transformer->layers[0].W2->data[0]);
    printf("RESULT B10 %.9f\\n", transformer->layers[0].B1->data[0]);
    printf("RESULT B20 %.9f\\n", transformer->layers[0].B2->data[0]);

    tensorFree(input);
    transformerFree(transformer, &modelConfig);
    motherMatrixFree();

    return 0;
}
""")

        sources = [
            str(validator_src),
            "src/tensor.c",
            "src/motherMatrix.c",
            "src/attention.c",
            "src/encoder.c",
            "src/threadPool.c",
            "training/attentionGrad.c",
            "training/encoderGrad.c",
            "training/lossFunctions.c",
            "training/optimizer.c",
            "training/tensorGrad.c",
            "training/trainLoop.c",
        ]

        import sys
        extra_cflags = os.environ.get("EXTRA_CFLAGS", "").split()
        if "--scalar" in sys.argv:
            extra_cflags.append("-DFORCE_SCALAR")

        cc = os.environ.get("CC", "gcc")
        cmd = [
            cc,
            *BUILD_FLAGS,
            "-Iinclude",
            "-Itraining",
            *extra_cflags,
            *sources,
            "-o",
            str(validator_bin),
            "-lm",
        ]
        run(cmd)

        c_outputs, c_gradients, torch_outputs = {}, {}, {}
        for config in CONFIGS:
            name, grad_path = config["name"], tmp_path / f"{config['name']}.grad"
            args = [str(config["seq_len"]), str(config["d_model"]), str(config["heads"]), str(grad_path)]
            c_outputs[name] = run([str(validator_bin), *args]).stdout
            torch_outputs[name] = pytorch_results(config["seq_len"], config["d_model"], config["heads"])
            c_gradients[name] = read_c_gradients(grad_path, torch_outputs[name][1])

    tolerance = 2e-8
    max_abs = 0.0
    worst_name = ""
    worst_loss = 0.0
    worst_grad, worst_grad_name = 0.0, ""
    failed = False
    report_lines = []

    report_lines.append("C model vs PyTorch on identical weights, one SGD step, lr=0.01")

    for config in CONFIGS:
        c_results = parse_c_results(c_outputs[config["name"]])
        torch_results, torch_grads = torch_outputs[config["name"]]

        report_lines.append("")
        report_lines.append(f"[{config['name']}] seqLen {config['seq_len']}, d_model {config['d_model']}, "
                            f"heads {config['heads']}, dk {config['d_model'] // config['heads']}")

        for name, c_value in c_results.items():
            torch_value = torch_results[name]
            diff = abs(c_value - torch_value)

            steps = diff / float32_ulp(torch_value)
            passed = diff <= tolerance or (name == "loss" and steps <= LOSS_STEPS)

            if name == "loss":
                worst_loss = max(worst_loss, diff)
            elif diff > max_abs:
                max_abs = diff
                worst_name = f"{name} ({config['name']})"

            if not passed:
                failed = True

            status = "MISMATCH" if not passed else (f"ok ({steps:.0f} float step{'' if round(steps) == 1 else 's'})" if diff > tolerance else "ok")
            report_lines.append(f"{name:<12}  C={c_value:.9f}  PyTorch={torch_value:.9f}  diff={diff:.2e}  {status}")

        for name in GRAD_NAMES:
            error = relative_error(c_gradients[config["name"]][name], torch_grads[name])
            passed = error <= GRAD_TOLERANCE # False for NaN
            if not passed:
                failed = True

            if error > worst_grad or (math.isnan(error) and not math.isnan(worst_grad)):
                worst_grad, worst_grad_name = error, f"{name} ({config['name']})"

            report_lines.append(f"grad {name:<7}  {torch_grads[name].numel():>5} values  relative error={error:.2e}  {'ok' if passed else 'MISMATCH'}")

    report_lines.append("")
    report_lines.append(f"tolerance: {tolerance} (loss: {tolerance} or {LOSS_STEPS} float steps)")
    report_lines.append(f"worst drift: {worst_name} at {max_abs:.2e}")
    report_lines.append(f"worst loss drift: {worst_loss:.2e}")
    report_lines.append(f"gradient tolerance: {GRAD_TOLERANCE} (relative, whole tensor)")
    report_lines.append(f"worst gradient error: {worst_grad_name} at {worst_grad:.2e}")

    if failed:
        report_lines.append("result: FAIL")
    else:
        report_lines.append("result: pass")

    report_text = "\n".join(report_lines) + "\n"
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(report_text)

    print(report_text)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
