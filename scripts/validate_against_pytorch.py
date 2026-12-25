# Gate A: one SGD step on three small models, the C code against PyTorch with the same start weights.
# --scalar builds the C code without NEON
from common import LAYER_NAMES, build, create_model, fill_pattern, model_loss, open_report, run

import math
import sys
import tempfile
from array import array
from pathlib import Path

import torch


# tiny = attention rows of 2-3 numbers, only the plain loops run
# neon = rows of 64 numbers, the NEON loops run
# odd = NEON loops and plain loops in the same row, and dk = 6 (not a power of 2)
# layer norm rows are always a multiple of 4 here, so only --scalar tests its plain loops
CONFIGS = [
    {"name": "tiny", "seq_len": 3, "d_model": 4, "heads": 2},
    {"name": "neon", "seq_len": 64, "d_model": 16, "heads": 2},
    {"name": "odd", "seq_len": 33, "d_model": 24, "heads": 4},
]

TOLERANCE = 2e-8

# the loss comes after the whole forward pass, its last bits change with the CPU
LOSS_STEPS = 4

# a weight moves only lr * gradient in one step, too little to show a wrong gradient,
# so every gradient is compared too: |C - PyTorch| / |PyTorch| for the whole tensor
GRAD_TOLERANCE = 1e-4

# the C program writes the gradients in this order
GRAD_NAMES = ["classW", "classB", *LAYER_NAMES]

C_MAIN = r"""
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

int main (int argc, char **argv) { // seqLen dModel heads layers gradientFile
    if (argc != 6 || !motherMatrixCreate((size_t)64 << 20)) return 1; // memory for the whole program
    ModelConfig modelConfig = readConfig(argv);

    Tensor *input = tensorCreate(modelConfig.seqLen, modelConfig.dModel);
    Transformer *transformer = transformerCreate(&modelConfig);
    fillPattern(input, 3);
    fillTransformerPattern(transformer, &modelConfig);

    float loss = trainSgd(transformer, input, 1, &modelConfig, 0.01f);
    if (!writeGradients(argv[5], transformer)) return 1; // the step keeps its gradients until the next one

    printf("RESULT loss %.9f\n", loss);
    printf("RESULT classW0 %.9f\n", transformer->classW->data[0]);
    printf("RESULT classW3 %.9f\n", transformer->classW->data[3]);
    printf("RESULT classB0 %.9f\n", transformer->classB->data[0]);
    printf("RESULT classB1 %.9f\n", transformer->classB->data[1]);
    printf("RESULT WQ0 %.9f\n", transformer->layers[0].W_Q->data[0]);
    printf("RESULT WK1 %.9f\n", transformer->layers[0].W_K->data[1]);
    printf("RESULT WV2 %.9f\n", transformer->layers[0].W_V->data[2]);
    printf("RESULT WO3 %.9f\n", transformer->layers[0].W_O->data[3]);
    printf("RESULT W10 %.9f\n", transformer->layers[0].W1->data[0]);
    printf("RESULT W20 %.9f\n", transformer->layers[0].W2->data[0]);
    printf("RESULT B10 %.9f\n", transformer->layers[0].B1->data[0]);
    printf("RESULT B20 %.9f\n", transformer->layers[0].B2->data[0]);

    tensorFree(input);
    transformerFree(transformer, &modelConfig);
    motherMatrixFree();

    return 0;
}
"""


def parse_c_results(output):
    results = {}
    for line in output.splitlines():
        if line.startswith("RESULT "):
            _, name, value = line.split()
            results[name] = float(value)

    return results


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


def pytorch_results(seq_len, d_model, heads):
    model = create_model(d_model, layers=1)
    loss = model_loss(model, fill_pattern((seq_len, d_model), 3), heads, true_class=1)
    loss.backward()

    params = {"classW": model["classW"], "classB": model["classB"], **model["layers"][0]}
    grads = {name: param.grad.clone() for name, param in params.items()}

    with torch.no_grad():
        for param in params.values():
            param -= 0.01 * param.grad

    def value(name, index):
        return float(params[name].detach().reshape(-1)[index])

    return {
        "loss": float(loss.detach()),
        "classW0": value("classW", 0), "classW3": value("classW", 3), "classB0": value("classB", 0), "classB1": value("classB", 1),
        "WQ0": value("W_Q", 0), "WK1": value("W_K", 1), "WV2": value("W_V", 2), "WO3": value("W_O", 3),
        "W10": value("W1", 0), "W20": value("W2", 0), "B10": value("B1", 0), "B20": value("B2", 0),
    }, grads


def float32_ulp(value):
    return 2.0 ** (math.frexp(abs(value))[1] - 24) if value else 2.0 ** -149


def relative_error(c_grad, torch_grad):
    torch_grad = torch_grad.reshape(-1).double()
    difference, size = float((c_grad - torch_grad).norm()), float(torch_grad.norm())
    if size == 0.0:
        return 0.0 if difference == 0.0 else math.inf
    return difference / size


def main():
    scalar = "--scalar" in sys.argv
    report = open_report("validationReport.txt")
    worst_value, worst_value_name = 0.0, ""
    worst_loss = 0.0
    worst_grad, worst_grad_name = 0.0, ""
    failed = False

    report(f"C model vs PyTorch on identical weights, one SGD step, lr=0.01{' (--scalar)' if scalar else ''}")

    with tempfile.TemporaryDirectory() as folder:
        binary = build(C_MAIN, folder, scalar)

        for config in CONFIGS:
            seq_len, d_model, heads = config["seq_len"], config["d_model"], config["heads"]
            report(f"\n[{config['name']}] seqLen {seq_len}, d_model {d_model}, heads {heads}, dk {d_model // heads}")

            grad_path = Path(folder) / "gradients"
            c_results = parse_c_results(run(binary, seq_len, d_model, heads, 1, grad_path))
            torch_results, torch_grads = pytorch_results(seq_len, d_model, heads)
            c_grads = read_c_gradients(grad_path, torch_grads)

            for name, torch_value in torch_results.items():
                c_value = c_results[name]
                diff = abs(c_value - torch_value)
                steps = diff / float32_ulp(torch_value)
                passed = diff <= TOLERANCE or (name == "loss" and steps <= LOSS_STEPS)
                failed = failed or not passed

                if name == "loss":
                    worst_loss = max(worst_loss, diff)
                elif diff > worst_value:
                    worst_value, worst_value_name = diff, f"{name} ({config['name']})"

                status = "MISMATCH" if not passed else (f"ok ({steps:.0f} float step{'' if round(steps) == 1 else 's'})" if diff > TOLERANCE else "ok")
                report(f"{name:<12}  C={c_value:.9f}  PyTorch={torch_value:.9f}  diff={diff:.2e}  {status}")

            for name in GRAD_NAMES:
                error = relative_error(c_grads[name], torch_grads[name])
                passed = error <= GRAD_TOLERANCE # False for NaN
                failed = failed or not passed

                if error > worst_grad or (math.isnan(error) and not math.isnan(worst_grad)):
                    worst_grad, worst_grad_name = error, f"{name} ({config['name']})"

                report(f"grad {name:<7}  {torch_grads[name].numel():>5} values  relative error={error:.2e}  {'ok' if passed else 'MISMATCH'}")

    report(f"\ntolerance: {TOLERANCE} (loss: {TOLERANCE} or {LOSS_STEPS} float steps)")
    report(f"worst drift: {worst_value_name} at {worst_value:.2e}")
    report(f"worst loss drift: {worst_loss:.2e}")
    report(f"gradient tolerance: {GRAD_TOLERANCE} (relative, whole tensor)")
    report(f"worst gradient error: {worst_grad_name} at {worst_grad:.2e}")
    report("result: FAIL" if failed else "result: pass")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
