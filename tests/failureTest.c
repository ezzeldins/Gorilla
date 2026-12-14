#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tensor.h"
#include "motherMatrix.h"
#include "encoder.h"
#include "../training/optimizer.h"
#include "../training/trainLoop.h"
#include "tests.h"

/*
    run the same work again and again, and each time make one more borrow fail:
    the 1st borrow, then the 2nd, ... until the work ends before the failure comes.
    so every borrow of the work fails once, and every time we check:
    - no crash (ASan in CI sees bad reads too)
    - the failure is reported (NULL or NAN), never a normal looking result
    - no memory is lost
    - a failed training step did not touch the weights
*/

static ModelConfig small = { .seqLen = 4, .dModel = 8, .heads = 2, .layers = 2, .dk = 4 };

// all weights in one malloc block, to compare before and after a step
static float *weightsCopy (Transformer *transformer, ModelConfig *config, size_t *count) {
    size_t total = (size_t)transformer->classW->rows * transformer->classW->cols + transformer->classB->cols;
    for (int i = 0; i < config->layers; i++) {
        EncoderLayer *layer = &transformer->layers[i];
        Tensor *weights[] = { layer->W_Q, layer->W_K, layer->W_V, layer->W_O, layer->W1, layer->W2, layer->B1, layer->B2 };
        for (int w = 0; w < 8; w++) total += (size_t)weights[w]->rows * weights[w]->cols;
    }

    float *copy = malloc(total * sizeof(float)), *at = copy;
    for (int i = 0; i < config->layers; i++) {
        EncoderLayer *layer = &transformer->layers[i];
        Tensor *weights[] = { layer->W_Q, layer->W_K, layer->W_V, layer->W_O, layer->W1, layer->W2, layer->B1, layer->B2 };
        for (int w = 0; w < 8; w++) {
            memcpy(at, weights[w]->data, sizeof(float) * weights[w]->rows * weights[w]->cols);
            at += weights[w]->rows * weights[w]->cols;
        }
    }
    memcpy(at, transformer->classW->data, sizeof(float) * transformer->classW->rows * transformer->classW->cols);
    at += transformer->classW->rows * transformer->classW->cols;
    memcpy(at, transformer->classB->data, sizeof(float) * transformer->classB->cols);

    *count = total;
    return copy;
}

static int sameWeights (Transformer *transformer, ModelConfig *config, float *before, size_t count) {
    size_t nowCount;
    float *now = weightsCopy(transformer, config, &nowCount);
    int same = nowCount == count && memcmp(now, before, count * sizeof(float)) == 0;
    free(now);
    return same;
}

static void forwardSweep (Transformer *transformer, Tensor *input) {
    size_t baseline = motherMatrixLive();
    int failures = 0, reported = 0, clean = 1;

    for (long n = 1; ; n++) {
        motherMatrixFailAfter(n);
        Tensor *output = encoderStack(input, transformer, small.layers, &small);
        Tensor *pooled = meanPool(output);
        Tensor *probs = classificationHead(pooled, transformer->classW, transformer->classB);
        int fired = !motherMatrixFailPending();
        motherMatrixFailAfter(0);

        tensorFree(output), tensorFree(pooled), tensorFree(probs);
        clean = clean && motherMatrixLive() == baseline;

        if (!fired) break; // the work needed fewer than n borrows: every one has failed once
        failures++;
        reported += probs == NULL;
    }

    printf("failureTest: forward pass, %d borrows failed one by one, %d reported\n", failures, reported);
    CHECK(failures > 0 && reported == failures);
    CHECK(clean);
}

static void trainSweep (Transformer *transformer, Tensor *input, int useAdam) {
    AdamOptimizer *optimizer = useAdam ? adamCreate(transformer, &small, 0.01f) : NULL;
    if (useAdam) CHECK(optimizer != NULL);

    // one good step first: the weight gradients are made once and stay, so after it the memory use is stable
    useAdam ? trainAdam(transformer, input, 1, &small, optimizer) : trainSgd(transformer, input, 1, &small, 0.01f);
    size_t baseline = motherMatrixLive();
    int failures = 0, reported = 0, untouched = 1, clean = 1, timestepKept = 1;

    for (long n = 1; ; n++) {
        size_t count;
        float *before = weightsCopy(transformer, &small, &count);
        int timestep = optimizer ? optimizer->timestep : 0;

        motherMatrixFailAfter(n);
        float loss = useAdam ? trainAdam(transformer, input, 1, &small, optimizer) : trainSgd(transformer, input, 1, &small, 0.01f);
        int fired = !motherMatrixFailPending();
        motherMatrixFailAfter(0);

        clean = clean && motherMatrixLive() == baseline;

        if (!fired) {
            CHECK(isfinite(loss)); // the last run had no failure: a normal step
            free(before);
            break;
        }

        failures++;
        reported += isnan(loss);
        untouched = untouched && sameWeights(transformer, &small, before, count);
        if (optimizer) timestepKept = timestepKept && optimizer->timestep == timestep;
        free(before);
    }

    printf("failureTest: %s step, %d borrows failed one by one, %d reported\n", useAdam ? "Adam" : "SGD", failures, reported);
    CHECK(failures > 0 && reported == failures);
    CHECK(untouched);
    CHECK(clean);
    CHECK(timestepKept);

    adamFree(optimizer, &small);
}

static void createSweep (Transformer *transformer) {
    size_t baseline = motherMatrixLive();
    int failures = 0, reportedModel = 0, reportedOptimizer = 0, clean = 1;

    for (long n = 1; ; n++) {
        motherMatrixFailAfter(n);
        Transformer *created = transformerCreate(&small);
        int fired = !motherMatrixFailPending();
        motherMatrixFailAfter(0);

        transformerFree(created, &small);
        clean = clean && motherMatrixLive() == baseline;
        if (!fired) break;
        failures++;
        reportedModel += created == NULL;
    }
    CHECK(failures > 0 && reportedModel == failures);

    failures = 0;
    for (long n = 1; ; n++) {
        motherMatrixFailAfter(n);
        AdamOptimizer *optimizer = adamCreate(transformer, &small, 0.01f);
        int fired = !motherMatrixFailPending();
        motherMatrixFailAfter(0);

        adamFree(optimizer, &small);
        clean = clean && motherMatrixLive() == baseline;
        if (!fired) break;
        failures++;
        reportedOptimizer += optimizer == NULL;
    }
    CHECK(failures > 0 && reportedOptimizer == failures);
    CHECK(clean);
}

static void badInputs (Transformer *transformer, Tensor *input) {
    size_t count;
    float *before = weightsCopy(transformer, &small, &count);

    printf("failureTest: the next error messages are expected\n");
    CHECK(isnan(trainSgd(transformer, input, 7, &small, 0.01f))); // class 7 of 2
    CHECK(isnan(trainSgd(transformer, NULL, 1, &small, 0.01f)));

    Tensor *wrongWidth = tensorCreate(small.seqLen, small.dModel + 1);
    randomDataFill(wrongWidth);
    CHECK(isnan(trainSgd(transformer, wrongWidth, 1, &small, 0.01f)));
    CHECK(encoderStack(wrongWidth, transformer, small.layers, &small) == NULL);

    CHECK(sameWeights(transformer, &small, before, count));

    tensorFree(wrongWidth);
    free(before);
}

void failureTest (void) {
    Transformer *transformer = transformerCreate(&small);
    Tensor *input = tensorCreate(small.seqLen, small.dModel);
    CHECK(transformer && input);
    if (!transformer || !input) {
        transformerFree(transformer, &small), tensorFree(input);
        return;
    }
    randomTransformerFill(transformer, &small), randomDataFill(input);

    forwardSweep(transformer, input);
    trainSweep(transformer, input, 0);
    trainSweep(transformer, input, 1);
    createSweep(transformer);
    badInputs(transformer, input);

    tensorFree(input);
    transformerFree(transformer, &small);
}
