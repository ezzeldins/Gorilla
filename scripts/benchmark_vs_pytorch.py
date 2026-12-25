# Speed of one training step (SGD), the C code against PyTorch on the CPU.
# --scalar also times the C code without NEON
from common import build, create_model, fill_pattern, model_loss, open_report, parameters, run

import sys
import tempfile
import time
from statistics import fmean

import torch


SEQ_LEN, D_MODEL, HEADS, LAYERS = 1024, 64, 8, 6
WARMUP, STEPS, TRIALS = 2, 10, 3
THREADS = [1, 4] # the C thread pool never uses more than 4

C_MAIN = r"""
#include <time.h>

int main (int argc, char **argv) { // seqLen dModel heads layers warmup steps
    if (argc != 7 || !motherMatrixCreate((size_t)512 << 20)) return 1; // memory for the whole program, peak is about 325 MB with 4 threads
    ModelConfig modelConfig = readConfig(argv);

    Tensor *input = tensorCreate(modelConfig.seqLen, modelConfig.dModel);
    Transformer *transformer = transformerCreate(&modelConfig);
    fillPattern(input, 3);
    fillTransformerPattern(transformer, &modelConfig);

    int warmup = atoi(argv[5]), steps = atoi(argv[6]);
    for (int i = 0; i < warmup; i++) trainSgd(transformer, input, 1, &modelConfig, 0.01f);

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int i = 0; i < steps; i++) trainSgd(transformer, input, 1, &modelConfig, 0.01f);
    clock_gettime(CLOCK_MONOTONIC, &end);

    printf("%.6f\n", (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9);

    tensorFree(input);
    transformerFree(transformer, &modelConfig);
    motherMatrixFree();

    return 0;
}
"""


def c_seconds(binary, threads):
    return float(run(binary, SEQ_LEN, D_MODEL, HEADS, LAYERS, WARMUP, STEPS, GORILLA_THREADS=str(threads)))


def pytorch_seconds(threads):
    torch.set_num_threads(threads)
    model = create_model(D_MODEL, LAYERS)
    x = fill_pattern((SEQ_LEN, D_MODEL), 3)

    for step in range(WARMUP + STEPS):
        if step == WARMUP:
            start = time.perf_counter()

        model_loss(model, x, HEADS, true_class=1).backward()
        with torch.no_grad():
            for param in parameters(model):
                param -= 0.01 * param.grad
                param.grad.zero_()

    return time.perf_counter() - start


def main():
    report = open_report("speedReport.txt")
    report(f"One training step: d_model={D_MODEL}, seq_len={SEQ_LEN}, layers={LAYERS}, heads={HEADS} (mean of {TRIALS} x {STEPS} steps)\n")

    with tempfile.TemporaryDirectory() as folder:
        programs = {"C": build(C_MAIN, folder)}
        if "--scalar" in sys.argv:
            programs["C, no NEON"] = build(C_MAIN, folder, scalar=True)

        seconds = {(name, threads): [] for name in [*programs, "PyTorch"] for threads in THREADS}
        for _ in range(TRIALS):
            for threads in THREADS:
                for name, binary in programs.items():
                    seconds[name, threads].append(c_seconds(binary, threads))
                seconds["PyTorch", threads].append(pytorch_seconds(threads))

    ms = {key: fmean(values) / STEPS * 1000 for key, values in seconds.items()}
    report(f"{'':<12}" + "".join(f"{threads:>4} thread{'s' if threads > 1 else ' '}" for threads in THREADS))
    for name in [*programs, "PyTorch"]:
        report(f"{name:<12}" + "".join(f"{ms[name, threads]:>9.1f} ms" for threads in THREADS))
    report(f"{'C / PyTorch':<12}" + "".join(f"{ms['C', threads] / ms['PyTorch', threads]:>10.2f}x" for threads in THREADS))


if __name__ == "__main__":
    main()
