#include "tensor.h"
#include "encoder.h"
#include "tests.h"

extern ModelConfig modelConfig;

void encoderTest (void) {
    int T = 7;
    Tensor *input = tensorCreate(T, modelConfig.dModel);
    Transformer *transformer = transformerCreate(&modelConfig);
    randomFill(input, 0.1f), randomModel(transformer, &modelConfig, 0.1f);

    Tensor *output = encoderStack(input, transformer, modelConfig.layers, &modelConfig);
    CHECK(output->rows == T && output->cols == modelConfig.dModel);

    float worstMean = 0.0f, worstVariance = 0.0f;
    for (int i = 0; i < T; i++) {
        double mean = 0.0, variance = 0.0;
        for (int j = 0; j < output->cols; j++) mean += output->data[i * output->cols + j] / output->cols;
        for (int j = 0; j < output->cols; j++) variance += pow(output->data[i * output->cols + j] - mean, 2) / output->cols;
        worstMean = worse(worstMean, fabs(mean)), worstVariance = worse(worstVariance, fabs(variance - 1.0));
    }
    CHECK(worstMean < 1e-5f && worstVariance < 1e-3f);

    Tensor *again = encoderStack(input, transformer, modelConfig.layers, &modelConfig);
    CHECK(maxDifference(output, again) == 0.0f);

    EncoderLayerCache cache;
    Tensor *plain = encoderLayerForward(input, &transformer->layers[0], &modelConfig);
    Tensor *cached = encoderLayerForwardCache(input, &transformer->layers[0], &modelConfig, &cache);
    CHECK(maxDifference(plain, cached) == 0.0f);
    encoderLayerCacheFree(&cache, &modelConfig);

    Tensor *pooled = meanPool(output), *probs = classificationHead(pooled, transformer->classW, transformer->classB);
    double column0 = 0.0;
    for (int i = 0; i < T; i++) column0 += output->data[i * output->cols] / T;
    CHECK_NEAR(pooled->data[0], column0, 1e-6);
    CHECK_NEAR(probs->data[0] + probs->data[1], 1.0, 1e-6);

    Tensor *all[] = { input, output, again, plain, cached, pooled, probs };
    for (int i = 0; i < 7; i++) tensorFree(all[i]);
    transformerFree(transformer, &modelConfig);
}
