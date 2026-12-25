#include <stdio.h>
#include "tensor.h"
#include "encoder.h"
#include "../training/lossFunctions.h"
#include "../training/optimizer.h"
#include "../training/trainLoop.h"
#include "tests.h"

static float lossOf (Transformer *transformer, Tensor *input, ModelConfig *config) {
    Tensor *output = encoderStack(input, transformer, config->layers, config);
    Tensor *pooled = meanPool(output), *probs = classificationHead(pooled, transformer->classW, transformer->classB);
    float loss = crossEntropyLoss(probs, 1);

    tensorFree(output), tensorFree(pooled), tensorFree(probs);
    return loss;
}

static float gradientError (Transformer *transformer, Tensor *input, Tensor *weight, int index) {
    float h = 1e-2f, saved = weight->data[index];
    weight->data[index] = saved + h;
    float lossUp = lossOf(transformer, input, &smallConfig);
    weight->data[index] = saved - h;
    float lossDown = lossOf(transformer, input, &smallConfig);
    weight->data[index] = saved;

    float numeric = (lossUp - lossDown) / (2.0f * h);
    return fabsf(numeric - weight->grad[index]) / (2e-4f + 2e-2f * fabsf(numeric));
}

static void gradientCheck (void) {
    Transformer *transformer = transformerCreate(&smallConfig);
    Tensor *input = tensorCreate(smallConfig.seqLen, smallConfig.dModel);
    randomModel(transformer, &smallConfig, 0.6f), randomFill(input, 1.0f);

    CHECK_NEAR(trainSgd(transformer, input, 1, &smallConfig, 0.0f), lossOf(transformer, input, &smallConfig), 1e-6);

    float worst = 0.0f;
    for (int l = 0; l < smallConfig.layers; l++) {
        EncoderLayer *layer = &transformer->layers[l];
        Tensor *weights[] = { layer->W_Q, layer->W_K, layer->W_V, layer->W_O, layer->W1, layer->W2, layer->B1, layer->B2 };
        for (int w = 0; w < 8; w++) {
            int last = weights[w]->rows * weights[w]->cols - 1;
            worst = worse(worst, gradientError(transformer, input, weights[w], 0));
            worst = worse(worst, gradientError(transformer, input, weights[w], last / 2));
            worst = worse(worst, gradientError(transformer, input, weights[w], last));
        }
    }
    for (int i = 0; i < smallConfig.dModel * 2; i++) worst = worse(worst, gradientError(transformer, input, transformer->classW, i));
    for (int i = 0; i < 2; i++) worst = worse(worst, gradientError(transformer, input, transformer->classB, i));

    printf("backwardTest: gradient check, worst error %.3f (1 = fail)\n", worst);
    CHECK(worst < 1.0f);

    tensorFree(input);
    transformerFree(transformer, &smallConfig);
}

static void optimizerSteps (void) {
    Transformer *transformer = transformerCreate(&smallConfig);
    randomModel(transformer, &smallConfig, 0.6f);
    AdamOptimizer *optimizer = adamCreate(transformer, &smallConfig, 0.001f);
    tensorRequiresGrad(transformer->classW);
    float *weight = &transformer->classW->data[0], before = *weight;

    transformer->classW->grad[0] = 0.5f;
    sgd(transformer->classW, 0.01f); // w -= lr * grad
    CHECK_NEAR(*weight - before, -0.005, 1e-7);

    before = *weight;
    adam(transformer->classW, &optimizer->classW, 0.001f, 0.9f, 0.999f, 1e-8f, 1); // step 1: lr * g / |g|
    CHECK_NEAR(*weight - before, -0.001, 1e-6);

    adamFree(optimizer, &smallConfig);
    transformerFree(transformer, &smallConfig);
}

static void trainingLearns (void) {
    Tensor *input = tensorCreate(3, modelConfig.dModel);
    Transformer *transformer = transformerCreate(&modelConfig);
    randomFill(input, 0.1f), randomModel(transformer, &modelConfig, 0.1f);
    AdamOptimizer *optimizer = adamCreate(transformer, &modelConfig, 0.01f);

    float first = trainAdam(transformer, input, 1, &modelConfig, optimizer), last = first;
    for (int step = 2; step <= 200; step++) last = trainAdam(transformer, input, 1, &modelConfig, optimizer);

    printf("backwardTest: Adam 200 steps, loss %f -> %f\n", first, last);
    CHECK(optimizer->timestep == 200 && last < 0.01f && last < first);

    adamFree(optimizer, &modelConfig);
    tensorFree(input);
    transformerFree(transformer, &modelConfig);
}

void backwardTest (void) {
    gradientCheck();
    optimizerSteps();
    trainingLearns();
}
