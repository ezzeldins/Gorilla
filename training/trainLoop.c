#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "trainLoop.h"
#include "tensorGrad.h"
#include "lossFunctions.h"
#include "encoderGrad.h"
#include "motherMatrix.h"

static float trainForwardBackward (Transformer *transformer, Tensor *input, int trueClass, ModelConfig *modelConfig) {
    if (trueClass < 0 || trueClass >= transformer->classes) {
        printf("train: bad class index %d for %d classes\n", trueClass, transformer->classes);
        return NAN;
    }

    long failures = motherMatrixFailures();
    Tensor **layerInputs = motherMatrixBorrow(sizeof(Tensor*) * (modelConfig->layers + 1));
    EncoderLayerCache *caches = motherMatrixBorrow(sizeof(EncoderLayerCache) * modelConfig->layers);
    if (!layerInputs || !caches) {
        motherMatrixReturn(layerInputs), motherMatrixReturn(caches);
        return NAN;
    }

    layerInputs[0] = input;
    for (int i = 0; i < modelConfig->layers; i++)
        layerInputs[i + 1] = encoderLayerForwardCache(layerInputs[i], &transformer->layers[i], modelConfig, &caches[i]);

    Tensor *pooled = meanPool(layerInputs[modelConfig->layers]);
    Tensor *probs = classificationHead(pooled, transformer->classW, transformer->classB);
    float loss = crossEntropyLoss(probs, trueClass);

    Tensor *dLogits = probs ? tensorCreate(probs->rows, probs->cols) : NULL;
    crossEntropyBackward(dLogits, probs, trueClass);
    classificationHeadBackward(pooled, transformer->classW, transformer->classB, dLogits);

    Tensor *dPooled = tensorCopyGrad(pooled);

    Tensor *dEncoderOutput = meanPoolBackward(layerInputs[modelConfig->layers], dPooled);
    Tensor *dInput = encoderStackBackwardCache(layerInputs, caches, transformer, modelConfig->layers, dEncoderOutput, modelConfig);

    tensorFree(dInput), tensorFree(dEncoderOutput), tensorFree(dPooled), tensorFree(dLogits);
    tensorFree(pooled), tensorFree(probs);

    for (int i = 1; i <= modelConfig->layers; i++)
        tensorFree(layerInputs[i]);
    motherMatrixReturn(layerInputs), motherMatrixReturn(caches);

    return motherMatrixFailures() == failures ? loss : NAN;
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
