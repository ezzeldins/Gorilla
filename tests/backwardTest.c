#include <stdio.h>
#include <stdlib.h>

#include "tensor.h"
#include "motherMatrix.h"
#include "../training/attentionGrad.h"
#include "encoder.h"
#include "../training/encoderGrad.h"
#include "../training/lossFunctions.h"
#include "../training/optimizer.h"
#include "../training/tensorGrad.h"
#include "../training/trainLoop.h"
#include "tests.h"

extern ModelConfig modelConfig;

static ModelConfig small = { .seqLen = 5, .dModel = 8, .heads = 2, .layers = 2, .dk = 4 };

static void fillScaled (Tensor *tensor, float range) {
    for (int i = 0; i < tensor->rows * tensor->cols; i++)
        tensor->data[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f * range;
}

static void fillModel (Transformer *transformer, ModelConfig *config) {
    for (int i = 0; i < config->layers; i++) {
        EncoderLayer *layer = &transformer->layers[i];
        fillScaled(layer->W_Q, 0.6f), fillScaled(layer->W_K, 0.6f), fillScaled(layer->W_V, 0.6f), fillScaled(layer->W_O, 0.6f);
        fillScaled(layer->W1, 0.6f), fillScaled(layer->W2, 0.6f), fillScaled(layer->B1, 0.2f), fillScaled(layer->B2, 0.2f);
    }
    fillScaled(transformer->classW, 0.6f), fillScaled(transformer->classB, 0.2f);
}

static float lossOf (Transformer *transformer, Tensor *input, int trueClass, ModelConfig *config) {
    Tensor *output = encoderStack(input, transformer, config->layers, config);
    Tensor *pooled = meanPool(output);
    Tensor *probs = classificationHead(pooled, transformer->classW, transformer->classB);
    float loss = crossEntropyLoss(probs, trueClass);

    tensorFree(output), tensorFree(pooled), tensorFree(probs);
    return loss;
}

static float gradientError (Transformer *transformer, Tensor *input, int trueClass, ModelConfig *config, Tensor *weight, int index) {
    const float h = 1e-2f;
    float saved = weight->data[index];

    weight->data[index] = saved + h;
    float lossUp = lossOf(transformer, input, trueClass, config);
    weight->data[index] = saved - h;
    float lossDown = lossOf(transformer, input, trueClass, config);
    weight->data[index] = saved;

    float numeric = (lossUp - lossDown) / (2.0f * h), analytic = weight->grad ? weight->grad[index] : NAN;
    float error = fabsf(numeric - analytic) / (2e-4f + 2e-2f * fabsf(numeric)); // float noise + 2% of the size
    return isnan(error) ? INFINITY : error;
}

static void gradientCheck (void) {
    Transformer *transformer = transformerCreate(&small);
    Tensor *input = tensorCreate(small.seqLen, small.dModel);
    CHECK(transformer && input);
    if (!transformer || !input) {
        transformerFree(transformer, &small), tensorFree(input);
        return;
    }
    fillModel(transformer, &small), fillScaled(input, 1.0f);

    // learning rate 0 = the step fills every ->grad and leaves the weights alone
    float loss = trainSgd(transformer, input, 1, &small, 0.0f);
    CHECK(!isnan(loss));
    CHECK_NEAR(loss, lossOf(transformer, input, 1, &small), 1e-6);

    float worst = 0.0f;
    int checked = 0;
    for (int l = 0; l < small.layers; l++) {
        EncoderLayer *layer = &transformer->layers[l];
        Tensor *weights[] = { layer->W_Q, layer->W_K, layer->W_V, layer->W_O, layer->W1, layer->W2, layer->B1, layer->B2 };

        for (int w = 0; w < 8; w++) {
            int size = weights[w]->rows * weights[w]->cols, indexes[] = { 0, size / 2, size - 1 };
            for (int k = 0; k < 3; k++, checked++) {
                float error = gradientError(transformer, input, 1, &small, weights[w], indexes[k]);
                if (error > worst) worst = error;
            }
        }
    }

    for (int i = 0; i < transformer->classW->rows * transformer->classW->cols; i++, checked++) {
        float error = gradientError(transformer, input, 1, &small, transformer->classW, i);
        if (error > worst) worst = error;
    }
    for (int i = 0; i < transformer->classB->cols; i++, checked++) {
        float error = gradientError(transformer, input, 1, &small, transformer->classB, i);
        if (error > worst) worst = error;
    }

    printf("backwardTest: gradient check on %d weights, worst error %.3f (1 = fail)\n", checked, worst);
    CHECK(worst < 1.0f);

    tensorFree(input);
    transformerFree(transformer, &small);
}

// the low memory backward: (runs each layer forward again)
// must give the same gradients as the cache one
static void lowMemoryBackwardMatches (void) {
    Transformer *transformer = transformerCreate(&small);
    Tensor *input = tensorCreate(small.seqLen, small.dModel), *dOutput = tensorCreate(small.seqLen, small.dModel);
    fillModel(transformer, &small), fillScaled(input, 1.0f), fillScaled(dOutput, 1.0f);

    Tensor *layerInputs[3] = { input, NULL, NULL };
    EncoderLayerCache caches[2];
    for (int i = 0; i < small.layers; i++)
        layerInputs[i + 1] = encoderLayerForwardCache(layerInputs[i], &transformer->layers[i], &small, &caches[i]);

    zeroTransformerGrad(transformer, &small);
    Tensor *dInputCache = encoderStackBackwardCache(layerInputs, caches, transformer, small.layers, dOutput, &small);
    Tensor *gradCache = tensorCreate(small.dModel, small.dModel);
    for (int i = 0; i < small.dModel * small.dModel; i++) gradCache->data[i] = transformer->layers[0].W_Q->grad[i];

    zeroTransformerGrad(transformer, &small);
    Tensor *dInputLowMemory = encoderStackBackward(layerInputs, transformer, small.layers, dOutput, &small);
    Tensor *gradLowMemory = tensorCreate(small.dModel, small.dModel);
    for (int i = 0; i < small.dModel * small.dModel; i++) gradLowMemory->data[i] = transformer->layers[0].W_Q->grad[i];

    CHECK(maxDifference(dInputCache, dInputLowMemory) < 1e-6f);
    CHECK(maxDifference(gradCache, gradLowMemory) < 1e-6f);

    tensorFree(dInputCache), tensorFree(dInputLowMemory), tensorFree(gradCache), tensorFree(gradLowMemory);
    tensorFree(layerInputs[1]), tensorFree(layerInputs[2]), tensorFree(input), tensorFree(dOutput);
    transformerFree(transformer, &small);
}

static void optimizerSteps (void) {
    Transformer *transformer = transformerCreate(&small);
    fillModel(transformer, &small);
    tensorRequiresGrad(transformer->classW);

    // sgd: w = w - lr * grad
    transformer->classW->grad[0] = 0.5f;
    float oldWeight = transformer->classW->data[0];
    sgd(transformer->classW, 0.01f);
    CHECK_NEAR(transformer->classW->data[0] - oldWeight, -0.005f, 1e-7);

    zeroGrad(transformer->classW);
    CHECK(transformer->classW->grad[0] == 0.0f);

    AdamOptimizer *optimizer = adamCreate(transformer, &small, 0.001f);
    CHECK(optimizer != NULL);
    transformer->classW->grad[0] = 0.5f;
    oldWeight = transformer->classW->data[0];
    adam(transformer->classW, &optimizer->classW, 0.001f, 0.9f, 0.999f, 1e-8f, 1);
    CHECK_NEAR(transformer->classW->data[0] - oldWeight, -0.001f, 1e-6);

    adamFree(optimizer, &small);
    transformerFree(transformer, &small);
}

static void trainingLearns (void) {
    Tensor *input = tensorCreate(3, modelConfig.dModel);
    randomDataFill(input);
    Transformer *transformer = transformerCreate(&modelConfig);
    randomTransformerFill(transformer, &modelConfig);
    AdamOptimizer *optimizer = adamCreate(transformer, &modelConfig, 0.01f);

    float firstLoss = NAN, lastLoss = NAN;
    int allFinite = 1;
    for (int step = 1; step <= 200; step++) {
        float loss = trainAdam(transformer, input, 1, &modelConfig, optimizer);
        allFinite = allFinite && isfinite(loss);
        if (step == 1) firstLoss = loss;
        lastLoss = loss;
    }

    printf("backwardTest: Adam 200 steps, loss %.6f -> %.6f\n", firstLoss, lastLoss);
    CHECK(allFinite);
    CHECK(optimizer->timestep == 200);
    CHECK(lastLoss < 0.01f && lastLoss < firstLoss);

    adamFree(optimizer, &modelConfig);
    tensorFree(input);
    transformerFree(transformer, &modelConfig);
}

void backwardTest (void) {
    gradientCheck();
    lowMemoryBackwardMatches();
    optimizerSteps();
    trainingLearns();
}
