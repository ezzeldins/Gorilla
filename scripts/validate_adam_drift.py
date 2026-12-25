# Gate B: 200 Adam steps on the full-size model, the loss of every step in C against PyTorch.
# --scalar builds the C code without NEON
from common import build, create_model, fill_pattern, model_loss, open_report, parameters, run

import math
import sys
import tempfile

import torch


SEQ_LEN, D_MODEL, HEADS, LAYERS = 1024, 64, 8, 6
STEPS = 200
TOLERANCE = 1e-4

C_MAIN = r"""
int main (int argc, char **argv) { // seqLen dModel heads layers steps
    if (argc != 6 || !motherMatrixCreate((size_t)512 << 20)) return 1; // memory for the whole program, peak is about 325 MB with 4 threads
    ModelConfig modelConfig = readConfig(argv);

    Tensor *input = tensorCreate(modelConfig.seqLen, modelConfig.dModel), *inputOther = tensorCreate(modelConfig.seqLen, modelConfig.dModel);
    Transformer *transformer = transformerCreate(&modelConfig);
    fillPattern(input, 3), fillPattern(inputOther, 7);
    fillTransformerPattern(transformer, &modelConfig);

    AdamOptimizer *optimizer = adamCreate(transformer, &modelConfig, 0.01f);

    for (int step = 0; step < atoi(argv[5]); step++) {
        // even steps: input, class 1 | odd steps: inputOther, class 0
        float loss = trainAdam(transformer, step % 2 ? inputOther : input, step % 2 ? 0 : 1, &modelConfig, optimizer);
        printf("STEP %d LOSS %.9f\n", step, loss);
    }

    adamFree(optimizer, &modelConfig);
    tensorFree(input), tensorFree(inputOther);
    transformerFree(transformer, &modelConfig);
    motherMatrixFree();

    return 0;
}
"""


def c_losses(scalar):
    with tempfile.TemporaryDirectory() as folder:
        output = run(build(C_MAIN, folder, scalar), SEQ_LEN, D_MODEL, HEADS, LAYERS, STEPS)
    return [float(line.split()[3]) for line in output.splitlines() if line.startswith("STEP ")]


def pytorch_losses():
    torch.set_num_threads(1)

    model = create_model(D_MODEL, LAYERS)
    optimizer = torch.optim.Adam(parameters(model), lr=0.01, betas=(0.9, 0.999), eps=1e-8)
    # two inputs with opposite labels, so the loss doesn't go to 0 and every step has real gradients
    x, x_other = fill_pattern((SEQ_LEN, D_MODEL), 3), fill_pattern((SEQ_LEN, D_MODEL), 7)

    losses = []
    for step in range(STEPS):
        loss = model_loss(model, x_other if step % 2 else x, HEADS, true_class=0 if step % 2 else 1)
        losses.append(float(loss.detach()))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return losses


def main():
    scalar = "--scalar" in sys.argv
    report = open_report("adam_drift_report.txt")

    report(f"Gate B: C model vs PyTorch, {STEPS} Adam steps, d_model={D_MODEL}, seq_len={SEQ_LEN}, layers={LAYERS}, heads={HEADS}{' (--scalar)' if scalar else ''}")
    report("two inputs with opposite labels (class 1, class 0), one per step\n")

    ours = c_losses(scalar)
    if len(ours) != STEPS:
        report(f"result: FAIL (the C model printed {len(ours)} losses, expected {STEPS})")
        return 1

    max_drift, worst_step, failed = 0.0, 0, False
    report(f"{'Step':<8}  {'C Loss':<14}  {'PyTorch Loss':<14}  {'Loss Diff':<12}  Status")

    for step, (c_loss, torch_loss) in enumerate(zip(ours, pytorch_losses())):
        diff = abs(c_loss - torch_loss)
        # NaN is never > or <= anything, so ask "is it ok?" and not "is it bad?"
        passed = diff <= TOLERANCE
        failed = failed or not passed

        # the first NaN stays the worst
        if diff > max_drift or (math.isnan(diff) and not math.isnan(max_drift)):
            max_drift, worst_step = diff, step

        if step == 0 or (step + 1) % 10 == 0 or not passed:
            report(f"{step:<8}  {c_loss:<14.9f}  {torch_loss:<14.9f}  {diff:<12.2e}  {'ok' if passed else 'DIVERGED'}")

    report(f"\ntolerance: {TOLERANCE:.2e}")
    report(f"worst drift: step {worst_step} at {max_drift:.2e}")
    report("result: FAIL (DIVERGED)" if failed else "result: pass")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
