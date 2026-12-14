#include <stdio.h>
#include <stdlib.h>

#include "tensor.h"
#include "encoder.h"
#include "tests.h"

extern ModelConfig modelConfig;

static float worse (float worst, double value) {
    if (isnan(value)) return INFINITY; // NaN must fail the check
    return value > worst ? (float)value : worst;
}

void encoderTest (void) {
    int T = 7;
    Tensor *input = tensorCreate(T, modelConfig.dModel);
    randomDataFill(input);

    Transformer *transformer = transformerCreate(&modelConfig);
    CHECK(transformer != NULL);
    if (!transformer) {
        tensorFree(input);
        return;
    }
    randomTransformerFill(transformer, &modelConfig);

    Tensor *output = encoderStack(input, transformer, modelConfig.layers, &modelConfig);
    CHECK(output && output->rows == T && output->cols == modelConfig.dModel);

    float worstMean = 0.0f, worstVariance = 0.0f;
    for (int i = 0; output && i < T; i++) {
        double mean = 0.0, variance = 0.0;
        for (int j = 0; j < output->cols; j++) mean += output->data[i * output->cols + j];
        mean /= output->cols;
        for (int j = 0; j < output->cols; j++) variance += pow(output->data[i * output->cols + j] - mean, 2);
        variance /= output->cols;

        worstMean = worse(worstMean, fabs(mean));
        worstVariance = worse(worstVariance, fabs(variance - 1.0));
    }
    CHECK(worstMean < 1e-5f);
    CHECK(worstVariance < 1e-3f);

    Tensor *again = encoderStack(input, transformer, modelConfig.layers, &modelConfig);
    CHECK(maxDifference(output, again) == 0.0f);

    EncoderLayerCache cache;
    Tensor *plain = encoderLayerForward(input, &transformer->layers[0], &modelConfig);
    Tensor *cached = encoderLayerForwardCache(input, &transformer->layers[0], &modelConfig, &cache);
    CHECK(maxDifference(plain, cached) == 0.0f);
    if (cached) encoderLayerCacheFree(&cache, &modelConfig);

    Tensor *pooled = meanPool(output);
    CHECK(pooled && pooled->rows == 1 && pooled->cols == modelConfig.dModel);
    double column0 = 0.0;
    for (int i = 0; output && i < T; i++) column0 += output->data[i * output->cols];
    CHECK_NEAR(pooled->data[0], column0 / T, 1e-6);

    Tensor *probs = classificationHead(pooled, transformer->classW, transformer->classB);
    CHECK(probs && probs->rows == 1 && probs->cols == transformer->classes);
    CHECK_NEAR(probs->data[0] + probs->data[1], 1.0f, 1e-6);
    CHECK(probs->data[0] > 0.0f && probs->data[1] > 0.0f);

    tensorFree(pooled), tensorFree(probs), tensorFree(again), tensorFree(plain), tensorFree(cached);
    tensorFree(input), tensorFree(output);
    transformerFree(transformer, &modelConfig);
}
