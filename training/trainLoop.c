#include <math.h>
#include <stdlib.h>
#include "trainLoop.h"
#include "lossFunctions.h"
#include "encoderGrad.h"
#include "motherMatrix.h"

static float trainForwardBackward (Transformer *transformer, Tensor *input, int trueClass, ModelConfig *modelConfig) {
    if (!transformer || !input || !modelConfig) {
        tensorErrorRaise();
        return NAN;
    }

    long errorsBefore = tensorErrors();

    Tensor **layerInputs = motherMatrixBorrow(sizeof(Tensor*) * (modelConfig->layers + 1));
    EncoderLayerCache *caches = motherMatrixBorrow(sizeof(EncoderLayerCache) * modelConfig->layers);
    if (!layerInputs || !caches) {
        motherMatrixReturn(layerInputs), motherMatrixReturn(caches);
        return NAN;
    }

    layerInputs[0] = input;
    int built = 0;
    for (int i = 0; i < modelConfig->layers; i++) {
        layerInputs[i + 1] = encoderLayerForwardCache(layerInputs[i], &transformer->layers[i], modelConfig, &caches[i]);
        if (!layerInputs[i + 1]) break; // this cache is already freed
        built++;
    }

    if (built < modelConfig->layers) {
        for (int i = 0; i < built; i++) {
            encoderLayerCacheFree(&caches[i], modelConfig);
            tensorFree(layerInputs[i + 1]);
        }
        motherMatrixReturn(layerInputs), motherMatrixReturn(caches);
        return NAN;
    }

    // from here every op takes NULL and gives NULL, so no early exit is needed
    Tensor *pooled = meanPool(layerInputs[modelConfig->layers]);
    Tensor *probs = classificationHead(pooled, transformer->classW, transformer->classB);
    float loss = crossEntropyLoss(probs, trueClass);

    Tensor *dLogits = probs ? tensorCreate(probs->rows, probs->cols) : NULL;
    crossEntropyBackward(dLogits, probs, trueClass);
    classificationHeadBackward(pooled, transformer->classW, transformer->classB, dLogits);

    Tensor *dPooled = pooled ? tensorCreate(pooled->rows, pooled->cols) : NULL;
    if (dPooled)
        for (int i = 0; i < pooled->rows * pooled->cols; i++)
            dPooled->data[i] = pooled->grad ? pooled->grad[i] : 0.0f;

    Tensor *dEncoderOutput = meanPoolBackward(layerInputs[modelConfig->layers], dPooled);
    Tensor *dInput = encoderStackBackwardCache(layerInputs, caches, transformer, modelConfig->layers, dEncoderOutput, modelConfig); // frees the caches

    tensorFree(dInput), tensorFree(dEncoderOutput), tensorFree(dPooled), tensorFree(dLogits);
    tensorFree(pooled), tensorFree(probs);

    for (int i = 1; i <= modelConfig->layers; i++)
        tensorFree(layerInputs[i]);
    motherMatrixReturn(layerInputs), motherMatrixReturn(caches);

    if (tensorErrors() != errorsBefore) return NAN;
    return loss;
}

float trainSgd (Transformer *transformer, Tensor *input, int trueClass, ModelConfig *modelConfig, float learningRate) {
    zeroTransformerGrad(transformer, modelConfig);
    float loss = trainForwardBackward(transformer, input, trueClass, modelConfig);
    if (!isnan(loss)) sgdTransformer(transformer, modelConfig, learningRate);

    return loss;
}

float trainAdam (Transformer *transformer, Tensor *input, int trueClass, ModelConfig *modelConfig, AdamOptimizer *optimizer) {
    zeroTransformerGrad(transformer, modelConfig);
    float loss = trainForwardBackward(transformer, input, trueClass, modelConfig);
    if (!isnan(loss)) adamTransformer(transformer, modelConfig, optimizer);

    return loss;
}
