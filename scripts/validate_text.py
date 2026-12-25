r"""Text gates: the C text model against PyTorch, same start weights and same letters.

Gate A: one Adam step on three shapes, every gradient must match.
Gate B: five Adam steps on the real shape, every weight must move the same way.

Both run apps/textGate.c. That program must do this:

    textGate <seqLen> <dModel> <heads> <layers> <steps> <text file> <weights file> <output file>

    1. Read the start weights from the weights file: raw floats, tensor->data of one tensor after the other, in this order:
       embedding (256 x dModel), classW (dModel x 256), classB (1 x 256),
       then W_Q, W_K, W_V, W_O, W1, W2, B1, B2 of each layer.
    2. Do <steps> Adam steps, learning rate 0.001. Step s (the first one is 0) reads seqLen letters, starting at
       letter s * seqLen of the text file. The right answer for each letter is the letter after it, so the file
       has steps * seqLen + 1 letters. Print every loss: printf("STEP %d LOSS %.9f\n", s, loss)
    3. Write to the output file, in the same order: all gradients of the last step, then all weights after it.

The model (a letter is one byte, 0 to 255, so read it as unsigned char):

    x[t] = embedding[letter t] + position[t]
    position[t][2k]     = sin(t / 10000^(2k / dModel))
    position[t][2k + 1] = cos(t / 10000^(2k / dModel))
    the layers are the ones in src/encoder.c, but a letter never sees the letters after it:
    their scores become -INFINITY before the softmax
    probs[t] = softmax(row t of the last layer * classW + classB), so every row guesses its next letter
    loss = average over the seqLen rows of -ln(probs[t][right answer])
"""

import math
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy
    import torch
except Exception as exc:
    print("PyTorch is required for validation: python3 -m pip install -r requirements.txt")
    print(f"import error: {exc}")
    sys.exit(2)

from validate_adam_drift import parse_c_results
from validate_against_pytorch import layer_norm_rows, relative_error


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "benchmarks" / "textReport.txt"
BUILD_FLAGS = (ROOT / ".buildflags").read_text().split()
PROGRAM = ROOT / "apps" / "textGate.c"

LEARNING_RATE = 0.001
MODEL_NAMES = ["embedding", "classW", "classB"]
LAYER_NAMES = ["W_Q", "W_K", "W_V", "W_O", "W1", "W2", "B1", "B2"]

# é is two bytes above 127: a signed char would read them as negative rows of the embedding table
SENTENCE = "été, the quick brown fox jumps over the lazy dog. ".encode()

# tiny = only the scalar remainder loops run
# odd = NEON loops and remainder loops in the same row, and dk = 6 (not a power of 2)
# real = the shape to train, big enough for the threads
SHAPES = [
    {"name": "tiny", "seq_len": 3, "d_model": 4, "heads": 2, "layers": 2},
    {"name": "odd", "seq_len": 33, "d_model": 24, "heads": 4, "layers": 2},
    {"name": "real", "seq_len": 128, "d_model": 64, "heads": 4, "layers": 6},
]

# LeakyReLU has a corner at 0. A value that lands almost on it can round to either side, and then two correct
# programs get different gradients. With this seed, no value of the first step comes closer to 0 than 2e-5,
# about 10 times the rounding error
SEED = 598

GRAD_LOSS_TOLERANCE = 1e-4
GRAD_TOLERANCE = 1e-4 # |C - PyTorch| / |PyTorch| for the whole tensor

# only a few steps: later a value does land on the corner, and Adam makes the difference bigger every step.
# After about 100 steps, the losses of two correct programs can be 0.1 apart
MOVE_STEPS = 5
MOVE_LOSS_TOLERANCE = 1e-2
MOVE_TOLERANCE = 0.05 # same formula as the gradients, for (weights after the steps - start weights)


def fail(reason):
    raise SystemExit(f"{reason}\nresult: FAIL")


def build(binary):
    sources = [PROGRAM, *sorted((ROOT / "src").glob("*.c")), *sorted((ROOT / "training").glob("*.c"))]
    sources = [str(source) for source in sources if source.name != "main.c"]

    extra_cflags = os.environ.get("EXTRA_CFLAGS", "").split()
    if "--scalar" in sys.argv:
        extra_cflags.append("-DFORCE_SCALAR")

    cc = os.environ.get("CC", "gcc")
    cmd = [cc, *BUILD_FLAGS, "-Iinclude", "-Itraining", *extra_cflags, *sources, "-o", str(binary), "-lm"]
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if result.returncode != 0:
        fail(f"{result.stderr}\napps/textGate.c does not compile")


def start_weights(shape):
    d_model, d_ff = shape["d_model"], shape["d_model"] * 4
    sizes = [(256, d_model), (d_model, 256), (1, 256)]
    for _ in range(shape["layers"]):
        sizes += [(d_model, d_model)] * 4 + [(d_model, d_ff), (d_ff, d_model), (1, d_ff), (1, d_model)]

    generator = torch.Generator().manual_seed(SEED)
    weights = []
    for i, (rows, cols) in enumerate(sizes):
        # random values between -limit and limit: 1 for the embedding, 0.1 for the biases, Xavier for the rest
        limit = 1.0 if i == 0 else 0.1 if rows == 1 else math.sqrt(6.0 / (rows + cols))
        weights.append((torch.rand(rows, cols, generator=generator) * 2 - 1) * limit)

    return weights


def pytorch_loss(weights, letters, shape):
    seq_len, d_model, heads = shape["seq_len"], shape["d_model"], shape["heads"]
    dk = d_model // heads
    embedding, classW, classB = weights[:3]

    t = torch.arange(seq_len, dtype=torch.float64).unsqueeze(1)
    angle = t / 10000.0 ** (torch.arange(0, d_model, 2, dtype=torch.float64) / d_model)
    position = torch.stack([torch.sin(angle), torch.cos(angle)], dim=2).reshape(seq_len, d_model)
    later = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1) # later[i][j] = letter j comes after letter i

    x = embedding[letters[:-1]] + position
    for i in range(3, len(weights), len(LAYER_NAMES)):
        W_Q, W_K, W_V, W_O, W1, W2, B1, B2 = weights[i:i + len(LAYER_NAMES)]
        Q, K, V = x @ W_Q, x @ W_K, x @ W_V

        head_outputs = []
        for h in range(heads):
            q, k, v = (tensor[:, h * dk:(h + 1) * dk] for tensor in (Q, K, V))
            scores = (q @ k.t() / math.sqrt(dk)).masked_fill(later, -math.inf)
            head_outputs.append(torch.softmax(scores, dim=1) @ v)

        x = layer_norm_rows(x + torch.cat(head_outputs, dim=1) @ W_O)
        hidden = x @ W1 + B1
        x = layer_norm_rows(x + torch.where(hidden > 0, hidden, hidden * 0.01) @ W2 + B2)

    return torch.nn.functional.cross_entropy(x @ classW + classB, letters[1:])


def pytorch_run(shape, steps, text, start):
    # double precision: the differences in the report are the rounding of the C side
    weights = [tensor.double().requires_grad_() for tensor in start]
    optimizer = torch.optim.Adam(weights, lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8)

    losses = []
    for step in range(steps):
        first = step * shape["seq_len"]
        letters = torch.tensor(list(text[first:first + shape["seq_len"] + 1]))
        loss = pytorch_loss(weights, letters, shape)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return losses, [tensor.grad for tensor in weights], [tensor.detach() for tensor in weights]


def c_run(binary, shape, steps, text, start):
    text_file, weights_file, output_file = (binary.with_name(name) for name in ("text", "weights", "output"))
    text_file.write_bytes(text)
    weights_file.write_bytes(b"".join(tensor.numpy().tobytes() for tensor in start))
    output_file.unlink(missing_ok=True) # an old output must never pass as a new one

    args = [shape["seq_len"], shape["d_model"], shape["heads"], shape["layers"], steps, text_file, weights_file, output_file]
    result = subprocess.run([str(binary), *map(str, args)], cwd=ROOT, text=True, capture_output=True)
    if result.returncode != 0:
        # a negative code is the signal that killed it, like SIGSEGV for a bad pointer
        reason = f"crashed ({signal.Signals(-result.returncode).name})" if result.returncode < 0 else f"stopped with exit code {result.returncode}"
        fail(f"{result.stdout}{result.stderr}\n[{shape['name']}] textGate {reason}")

    losses = parse_c_results(result.stdout)
    if len(losses) != steps:
        fail(f"[{shape['name']}] textGate printed {len(losses)} losses, expected {steps}")

    values = numpy.fromfile(output_file, dtype=numpy.float32) if output_file.exists() else []
    expected = 2 * sum(tensor.numel() for tensor in start)
    if len(values) != expected:
        fail(f"[{shape['name']}] textGate wrote {len(values)} floats, expected {expected} (all gradients, then all weights)")

    tensors, first = [], 0
    for tensor in start + start:
        tensors.append(torch.from_numpy(values[first:first + tensor.numel()]).double())
        first += tensor.numel()

    return losses, tensors[:len(start)], tensors[len(start):]


def compare(gate, shape, steps, binary, report_lines):
    start = start_weights(shape)
    size = steps * shape["seq_len"] + 1
    text = (SENTENCE * (size // len(SENTENCE) + 1))[:size]
    c_losses, c_grads, c_weights = c_run(binary, shape, steps, text, start)
    torch_losses, torch_grads, torch_weights = pytorch_run(shape, steps, text, start)

    if gate == "A":
        what, loss_tolerance, tolerance = "gradient", GRAD_LOSS_TOLERANCE, GRAD_TOLERANCE
        errors = [relative_error(c, t) for c, t in zip(c_grads, torch_grads)]
    else:
        what, loss_tolerance, tolerance = "movement", MOVE_LOSS_TOLERANCE, MOVE_TOLERANCE
        errors = [relative_error(c - s.reshape(-1).double(), t - s.double()) for c, t, s in zip(c_weights, torch_weights, start)]

    report_lines.append("")
    report_lines.append(f"Gate {gate} [{shape['name']}] {steps} Adam step{'' if steps == 1 else 's'}, seqLen {shape['seq_len']}, "
                        f"d_model {shape['d_model']}, heads {shape['heads']}, layers {shape['layers']}")
    all_passed = True

    # NaN is never <= anything, so it always fails
    for step, (c_loss, torch_loss) in enumerate(zip(c_losses, torch_losses)):
        diff = abs(c_loss - torch_loss)
        passed = diff <= loss_tolerance
        all_passed = all_passed and passed
        report_lines.append(f"loss, step {step}  C={c_loss:.9f}  PyTorch={torch_loss:.9f}  diff={diff:.2e}  {'ok' if passed else 'MISMATCH'}")

    # one line per name: the layer with the biggest error
    for i, name in enumerate(MODEL_NAMES + LAYER_NAMES):
        places = [i] if i < 3 else range(i, len(start), len(LAYER_NAMES))
        worst = max(places, key=lambda place: (math.isnan(errors[place]), errors[place]))
        passed = errors[worst] <= tolerance
        all_passed = all_passed and passed
        where = "" if i < 3 else f"  (worst: layer {(worst - 3) // len(LAYER_NAMES) + 1})"
        report_lines.append(f"{what} {name:<9}  relative error={errors[worst]:.2e}  {'ok' if passed else 'MISMATCH'}{where}")

    report_lines.append(f"tolerance: loss {loss_tolerance}, {what} {tolerance}")
    return all_passed


def main():
    if not PROGRAM.exists():
        print("apps/textGate.c does not exist yet. What it must do is at the top of scripts/validate_text.py")
        return 2

    report_lines = [f"C text model vs PyTorch, same start weights, same letters, Adam, lr={LEARNING_RATE}"]
    with tempfile.TemporaryDirectory() as tmpdir:
        binary = Path(tmpdir) / "textGate"
        build(binary)
        results = [compare("A", shape, 1, binary, report_lines) for shape in SHAPES]
        results.append(compare("B", SHAPES[-1], MOVE_STEPS, binary, report_lines))

    report_lines.append("")
    report_lines.append("result: pass" if all(results) else "result: FAIL")

    report_text = "\n".join(report_lines) + "\n"
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(report_text)

    print(report_text)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
