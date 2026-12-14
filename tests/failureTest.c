#ifndef MOTHER_MATRIX_FAULTS
#error "the failure test needs -DMOTHER_MATRIX_FAULTS (make adds it)"
#endif

#include <stdio.h>
#include "tensor.h"
#include "motherMatrix.h"
#include "encoder.h"
#include "../training/optimizer.h"
#include "../training/trainLoop.h"
#include "tests.h"

/*
    run some work with its 1st borrow failing, then its 2nd, ... until it needs fewer borrows than that.
    every run must report its failure (and only then), and give back all its memory.
*/

static Transformer *transformer;
static Tensor *input;
static AdamOptimizer *optimizer;

static unsigned long long hashTensor (unsigned long long hash, Tensor *tensor) {
    unsigned char *bytes = (unsigned char *)tensor->data;
    for (size_t i = 0; i < sizeof(float) * tensor->rows * tensor->cols; i++) hash = (hash ^ bytes[i]) * 1099511628211ull;
    return hash;
}

static unsigned long long weightsHash (void) {
    unsigned long long hash = 14695981039346656037ull;
    for (int l = 0; l < smallConfig.layers; l++) {
        EncoderLayer *layer = &transformer->layers[l];
        Tensor *weights[] = { layer->W_Q, layer->W_K, layer->W_V, layer->W_O, layer->W1, layer->W2, layer->B1, layer->B2 };
        for (int w = 0; w < 8; w++) hash = hashTensor(hash, weights[w]);
    }
    return hashTensor(hashTensor(hash, transformer->classW), transformer->classB);
}

static int forward (void) {
    Tensor *output = encoderStack(input, transformer, smallConfig.layers, &smallConfig);
    Tensor *pooled = meanPool(output), *probs = classificationHead(pooled, transformer->classW, transformer->classB);
    int failed = probs == NULL;

    tensorFree(output), tensorFree(pooled), tensorFree(probs);
    return failed;
}

static int stepSgd (void) {
    unsigned long long before = weightsHash();
    if (!isnan(trainSgd(transformer, input, 1, &smallConfig, 0.01f))) return 0;
    return weightsHash() == before ? 1 : -1;
}

static int stepAdam (void) {
    unsigned long long before = weightsHash();
    int timestep = optimizer->timestep;
    if (!isnan(trainAdam(transformer, input, 1, &smallConfig, optimizer))) return 0;
    return weightsHash() == before && optimizer->timestep == timestep ? 1 : -1;
}

static int createModel (void) {
    Transformer *created = transformerCreate(&smallConfig);
    transformerFree(created, &smallConfig);
    return created == NULL;
}

static int createAdam (void) {
    AdamOptimizer *created = adamCreate(transformer, &smallConfig, 0.01f);
    adamFree(created, &smallConfig);
    return created == NULL;
}

static void sweep (const char *name, int (*work) (void)) {
    size_t live = motherMatrixLive();
    int ok = 1;
    long n = 1;

    for (;; n++) {
        long failures = motherMatrixFailures();
        motherMatrixFailAfter(n);
        int reported = work();
        motherMatrixFailAfter(0);

        int failed = motherMatrixFailures() != failures;
        ok = ok && reported == failed && motherMatrixLive() == live;
        if (!failed) break;
    }

    printf("failureTest: %s, %ld borrows failed one by one\n", name, n - 1);
    checkResult(ok && n > 1, __FILE__, __LINE__, name);
}

void failureTest (void) {
    transformer = transformerCreate(&smallConfig);
    input = tensorCreate(smallConfig.seqLen, smallConfig.dModel);
    randomModel(transformer, &smallConfig, 0.6f), randomFill(input, 1.0f);
    optimizer = adamCreate(transformer, &smallConfig, 0.01f);
    trainAdam(transformer, input, 1, &smallConfig, optimizer); // makes the weight gradients, they stay

    sweep("forward", forward);
    sweep("SGD step", stepSgd);
    sweep("Adam step", stepAdam);
    sweep("transformerCreate", createModel);
    sweep("adamCreate", createAdam);

    printf("failureTest: the next errors are expected\n");
    unsigned long long before = weightsHash();
    Tensor *wrongWidth = tensorCreate(smallConfig.seqLen, smallConfig.dModel + 1);
    randomFill(wrongWidth, 1.0f);
    CHECK(isnan(trainSgd(transformer, input, 7, &smallConfig, 0.01f)) && isnan(trainSgd(transformer, wrongWidth, 1, &smallConfig, 0.01f)));
    CHECK(weightsHash() == before);

    tensorFree(wrongWidth), tensorFree(input);
    adamFree(optimizer, &smallConfig);
    transformerFree(transformer, &smallConfig);
}
