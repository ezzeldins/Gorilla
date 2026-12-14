#include <stdlib.h>
#include "tensor.h"
#include "tensorGrad.h"
#include "attention.h"
#include "attentionGrad.h"
#include "encoderGrad.h"
#include "motherMatrix.h"
#include "threadPool.h"

static void tensorZeroData (Tensor *tensor) {
    if (!tensor) return;

    int totalSize = tensor->rows * tensor->cols;
    for (int i = 0; i < totalSize; i++) tensor->data[i] = 0.0f;
}

static Tensor *tensorCopyData (Tensor *tensor) {
    if (!tensor) return NULL;

    Tensor *copy = tensorCreate(tensor->rows, tensor->cols);
    if (!copy) return NULL;

    int totalSize = tensor->rows * tensor->cols;
    for (int i = 0; i < totalSize; i++)
        copy->data[i] = tensor->data[i];

    return copy;
}

static Tensor *tensorCopyGrad (Tensor *tensor) {
    if (!tensor) return NULL;

    Tensor *copy = tensorCreate(tensor->rows, tensor->cols);
    if (!copy) return NULL;

    int totalSize = tensor->rows * tensor->cols;
    for (int i = 0; i < totalSize; i++)
        copy->data[i] = tensor->grad ? tensor->grad[i] : 0.0f;

    return copy;
}

static void tensorSliceBackward (Tensor *tensor, Tensor *sliceGrad, int colStart) {
    if (!tensor || !sliceGrad) {
        tensorErrorRaise();
        return;
    }

    for (int i = 0; i < sliceGrad->rows; i++)
        for (int j = 0; j < sliceGrad->cols; j++)
            tensor->data[i * tensor->cols + colStart + j] += sliceGrad->data[i * sliceGrad->cols + j];
}

void classificationHeadBackward (Tensor *pooled, Tensor *classW, Tensor *classB, Tensor *dLogits) {
    addBiasBackward(classB, dLogits);   
    multiplyBackwardA(pooled, classW, dLogits), multiplyBackwardB(pooled, classW, dLogits);
}

Tensor *meanPoolBackward (Tensor *input, Tensor *dPooled) {
    if (!input || !dPooled) return NULL;

    Tensor *dInput = tensorCreate(input->rows, input->cols);
    if (!dInput) return NULL;
    tensorZeroData(dInput);

    for (int i = 0; i < input->rows; i++)
        for (int j = 0; j < input->cols; j++)
            dInput->data[i * input->cols + j] += dPooled->data[j] / (float)input->rows;

    return dInput;
}

// low memory: compute this one layer's forward again, then go backward
Tensor *encoderLayerBackward (Tensor *input, EncoderLayer *layer, Tensor *dOutput, ModelConfig *modelConfig) {
    EncoderLayerCache cache;
    Tensor *output = encoderLayerForwardCache(input, layer, modelConfig, &cache);
    if (!output) return NULL; // the cache is already freed
    tensorFree(output);

    Tensor *dInput = encoderLayerBackwardCache(input, layer, &cache, dOutput, modelConfig);
    encoderLayerCacheFree(&cache, modelConfig);

    return dInput;
}

typedef struct { Tensor *Q, *K, *V, *dConcatenatedHeads, *dQ, *dK, *dV; EncoderLayerCache *cache; ModelConfig *modelConfig; } HeadsBackwardJob;

static void headsBackward (void *context, int start, int end) { // each head writes only its own columns
    HeadsBackwardJob *job = context;
    Tensor *Q = job->Q, *K = job->K, *V = job->V, *dConcatenatedHeads = job->dConcatenatedHeads, *dQ = job->dQ, *dK = job->dK, *dV = job->dV;
    EncoderLayerCache *cache = job->cache;
    ModelConfig *modelConfig = job->modelConfig;

    int dHead = modelConfig->dModel / modelConfig->heads;
    for (int h = start; h < end; h++) {
        int colStart = h * dHead, colEnd = colStart + dHead;

        Tensor *q = tensorSlice(Q, colStart, colEnd), *k = tensorSlice(K, colStart, colEnd), *v = tensorSlice(V, colStart, colEnd);
        Tensor *dHeadOut = tensorSlice(dConcatenatedHeads, colStart, colEnd);
        Tensor *dQHead = NULL, *dKHead = NULL, *dVHead = NULL;
        if (q && k && v) dQHead = tensorCreate(q->rows, q->cols), dKHead = tensorCreate(k->rows, k->cols), dVHead = tensorCreate(v->rows, v->cols);
        tensorZeroData(dQHead), tensorZeroData(dKHead), tensorZeroData(dVHead);

        if (dQHead && dKHead && dVHead && dHeadOut) { // else a borrow failed and was counted: skip this head
            singleHeadAttentionBackwardCache(q, k, v, cache->probabilities[h], dHeadOut, dQHead, dKHead, dVHead, modelConfig->dk);
            tensorSliceBackward(dQ, dQHead, colStart), tensorSliceBackward(dK, dKHead, colStart), tensorSliceBackward(dV, dVHead, colStart);
        }

        tensorFree(cache->probabilities[h]);
        cache->probabilities[h] = NULL;

        tensorFree(q), tensorFree(k), tensorFree(v), tensorFree(dHeadOut);
        tensorFree(dQHead), tensorFree(dKHead), tensorFree(dVHead);
    }
}

// fast way: the forward pass already saved everything in the cache
Tensor *encoderLayerBackwardCache (Tensor *input, EncoderLayer *layer, EncoderLayerCache *cache, Tensor *dOutput, ModelConfig *modelConfig) {
    if (!input || !cache || !dOutput || !cache->probabilities || !cache->Q || !cache->K || !cache->V ||
        !cache->concatenatedHeads || !cache->firstResidualConnection || !cache->x || !cache->hidden ||
        !cache->leakyHidden || !cache->secondResidualConnection) {
        tensorErrorRaise();
        return NULL;
    }

    long errorsBefore = tensorErrors();
    Tensor *Q = cache->Q, *K = cache->K, *V = cache->V, *concatenatedHeads = cache->concatenatedHeads;
    Tensor *firstResidualConnection = cache->firstResidualConnection, *x = cache->x;
    Tensor *hidden = cache->hidden, *leakyHidden = cache->leakyHidden;
    Tensor *secondResidualConnection = cache->secondResidualConnection;

    layerNormBackward(secondResidualConnection, dOutput);

    Tensor *dSecondResidualConnection = tensorCopyGrad(secondResidualConnection);
    Tensor *dX = tensorCopyData(dSecondResidualConnection);
    Tensor *dFfnOut = tensorCopyData(dSecondResidualConnection);

    addBiasBackward(layer->B2, dFfnOut);
    multiplyBackwardB(leakyHidden, layer->W2, dFfnOut);

    Tensor *dLeakyHidden = tensorCreate(leakyHidden->rows, leakyHidden->cols);
    tensorZeroData(dLeakyHidden);
    multiplyBackwardAData(leakyHidden, layer->W2, dFfnOut, dLeakyHidden);

    leakyReluBackward(hidden, dLeakyHidden, 0.01f);
    Tensor *dHidden = tensorCopyGrad(hidden);

    addBiasBackward(layer->B1, dHidden);
    multiplyBackwardB(x, layer->W1, dHidden);
    multiplyBackwardAData(x, layer->W1, dHidden, dX);

    layerNormBackward(firstResidualConnection, dX);
    Tensor *dFirstResidualConnection = tensorCopyGrad(firstResidualConnection);
    Tensor *dInput = tensorCopyData(dFirstResidualConnection);
    Tensor *dAttentionOut = tensorCopyData(dFirstResidualConnection);

    multiplyBackwardB(concatenatedHeads, layer->W_O, dAttentionOut);

    Tensor *dConcatenatedHeads = tensorCreate(concatenatedHeads->rows, concatenatedHeads->cols);
    tensorZeroData(dConcatenatedHeads);
    multiplyBackwardAData(concatenatedHeads, layer->W_O, dAttentionOut, dConcatenatedHeads);

    Tensor *dQ = tensorCreate(Q->rows, Q->cols), *dK = tensorCreate(K->rows, K->cols), *dV = tensorCreate(V->rows, V->cols);
    tensorZeroData(dQ), tensorZeroData(dK), tensorZeroData(dV);

    HeadsBackwardJob headsJob = { Q, K, V, dConcatenatedHeads, dQ, dK, dV, cache, modelConfig };
    if (!dConcatenatedHeads || !dQ || !dK || !dV) tensorErrorRaise(); // no heads backward without them
    else if ((long)Q->rows * Q->rows < SMALL_HEADS) headsBackward(&headsJob, 0, modelConfig->heads);
    else threadPoolRun(headsBackward, &headsJob, modelConfig->heads);

    multiplyBackwardB(input, layer->W_Q, dQ), multiplyBackwardAData(input, layer->W_Q, dQ, dInput);
    multiplyBackwardB(input, layer->W_K, dK), multiplyBackwardAData(input, layer->W_K, dK, dInput);
    multiplyBackwardB(input, layer->W_V, dV), multiplyBackwardAData(input, layer->W_V, dV, dInput);

    tensorFree(dSecondResidualConnection);
    tensorFree(dX), tensorFree(dFfnOut), tensorFree(dLeakyHidden), tensorFree(dHidden), tensorFree(dFirstResidualConnection);
    tensorFree(dAttentionOut), tensorFree(dConcatenatedHeads), tensorFree(dQ), tensorFree(dK), tensorFree(dV);

    if (tensorErrors() != errorsBefore) {
        tensorFree(dInput);
        return NULL;
    }

    return dInput;
}

Tensor *encoderStackBackward (Tensor **layerInputs, Transformer *transformer, int numLayers, Tensor *dOutput, ModelConfig *modelConfig) {
    Tensor *currentGrad = tensorCopyData(dOutput);

    for (int i = numLayers - 1; i >= 0 && currentGrad; i--) {
        Tensor *nextGrad = encoderLayerBackward(layerInputs[i], &transformer->layers[i], currentGrad, modelConfig);
        tensorFree(currentGrad);
        currentGrad = nextGrad;
    }

    return currentGrad;
}

Tensor *encoderStackBackwardCache (Tensor **layerInputs, EncoderLayerCache *caches, Transformer *transformer, int numLayers, Tensor *dOutput, ModelConfig *modelConfig) {
    Tensor *currentGrad = tensorCopyData(dOutput);

    for (int i = numLayers - 1; i >= 0; i--) {
        Tensor *nextGrad = currentGrad ? encoderLayerBackwardCache(layerInputs[i], &transformer->layers[i], &caches[i], currentGrad, modelConfig) : NULL;
        encoderLayerCacheFree(&caches[i], modelConfig);
        tensorFree(currentGrad);
        currentGrad = nextGrad;
    }

    return currentGrad;
}
