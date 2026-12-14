#include "tensor.h"
#include "attention.h"
#include "encoder.h"
#include "motherMatrix.h"

Transformer *transformerCreate (ModelConfig *modelConfig) {
    Transformer *transformer = motherMatrixBorrow(sizeof(Transformer));
    if (!transformer) return NULL;

    transformer->layers = motherMatrixBorrow(sizeof(EncoderLayer) * modelConfig->layers);
    if (!transformer->layers) {
        motherMatrixReturn(transformer);
        return NULL;
    }

    int dFF = modelConfig->dModel * 4;
    for (int i = 0; i < modelConfig->layers; i++) {
        transformer->layers[i].W_Q = tensorCreate(modelConfig->dModel, modelConfig->dModel);
        transformer->layers[i].W_K = tensorCreate(modelConfig->dModel, modelConfig->dModel);
        transformer->layers[i].W_V = tensorCreate(modelConfig->dModel, modelConfig->dModel);
        transformer->layers[i].W_O = tensorCreate(modelConfig->dModel, modelConfig->dModel);
        
        transformer->layers[i].W1 = tensorCreate(modelConfig->dModel, dFF);
        transformer->layers[i].W2 = tensorCreate(dFF, modelConfig->dModel);
        transformer->layers[i].B1 = tensorCreate(1, dFF);
        transformer->layers[i].B2 = tensorCreate(1, modelConfig->dModel);
    }

    transformer->classes = 2;
    transformer->classW = tensorCreate(modelConfig->dModel, transformer->classes);
    transformer->classB = tensorCreate(1, transformer->classes);

    int complete = transformer->classW && transformer->classB;
    for (int i = 0; i < modelConfig->layers; i++) {
        EncoderLayer *layer = &transformer->layers[i];
        complete = complete && layer->W_Q && layer->W_K && layer->W_V && layer->W_O && layer->W1 && layer->W2 && layer->B1 && layer->B2;
    }

    if (!complete) {
        transformerFree(transformer, modelConfig);
        return NULL;
    }

    return transformer;
}

void transformerFree (Transformer *transformer, ModelConfig *modelConfig) {
    if (!transformer) return;

    if (transformer->layers) {
        for (int i = 0; i < modelConfig->layers; i++) {
            tensorFree(transformer->layers[i].W_Q);
            tensorFree(transformer->layers[i].W_K);
            tensorFree(transformer->layers[i].W_V);
            tensorFree(transformer->layers[i].W_O);
            tensorFree(transformer->layers[i].W1);
            tensorFree(transformer->layers[i].W2);
            tensorFree(transformer->layers[i].B1);
            tensorFree(transformer->layers[i].B2);
        }
        motherMatrixReturn(transformer->layers);
    }

    tensorFree(transformer->classW), tensorFree(transformer->classB);

    motherMatrixReturn(transformer);
}

Tensor *feedForward (Tensor *x, Tensor *W1, Tensor *B1, Tensor *W2, Tensor *B2) {
    Tensor *theta = multiply(x, W1);
    Tensor *h = addBias(theta, B1);
    tensorFree(theta);

    Tensor *leakyH = leakyRelu(h, 0.01);
    tensorFree(h);

    Tensor *beta = multiply(leakyH, W2);
    tensorFree(leakyH);

    Tensor *FFN = addBias(beta, B2);
    tensorFree(beta);

    return FFN;
}

Tensor *encoderLayerForward (Tensor *input, EncoderLayer *layer, ModelConfig *modelConfig) {
    EncoderLayerCache cache;
    Tensor *output = encoderLayerForwardCache(input, layer, modelConfig, &cache);
    encoderLayerCacheFree(&cache, modelConfig);

    return output;
}

static int cacheComplete (EncoderLayerCache *cache, ModelConfig *modelConfig) {
    if (!cache->probabilities) return 0;
    for (int h = 0; h < modelConfig->heads; h++)
        if (!cache->probabilities[h]) return 0;

    return cache->Q && cache->K && cache->V && cache->concatenatedHeads && cache->firstResidualConnection &&
           cache->x && cache->hidden && cache->leakyHidden && cache->secondResidualConnection;
}

Tensor *encoderLayerForwardCache (Tensor *input, EncoderLayer *layer, ModelConfig *modelConfig, EncoderLayerCache *cache) {
    cache->Q = multiply(input, layer->W_Q), cache->K = multiply(input, layer->W_K), cache->V = multiply(input, layer->W_V);

    cache->probabilities = motherMatrixBorrow(sizeof(Tensor*) * modelConfig->heads);
    Tensor **heads = NULL;
    if (cache->probabilities) {
        for (int h = 0; h < modelConfig->heads; h++) cache->probabilities[h] = NULL;
        heads = multiHeadAttentionCache(cache->Q, cache->K, cache->V, modelConfig, cache->probabilities);
    }

    cache->concatenatedHeads = tensorConcat(heads, modelConfig);
    if (heads) {
        for (int h = 0; h < modelConfig->heads; h++) tensorFree(heads[h]);
        motherMatrixReturn(heads);
    }

    Tensor *attentionOut = multiply(cache->concatenatedHeads, layer->W_O);
    cache->firstResidualConnection = add(input, attentionOut);
    tensorFree(attentionOut);

    cache->x = layerNormalization(cache->firstResidualConnection);

    Tensor *theta = multiply(cache->x, layer->W1);
    cache->hidden = addBias(theta, layer->B1);
    tensorFree(theta);

    cache->leakyHidden = leakyRelu(cache->hidden, 0.01f);
    Tensor *beta = multiply(cache->leakyHidden, layer->W2);
    Tensor *ffnOut = addBias(beta, layer->B2);
    tensorFree(beta);

    cache->secondResidualConnection = add(cache->x, ffnOut);
    tensorFree(ffnOut);

    Tensor *output = layerNormalization(cache->secondResidualConnection);
    if (!output || !cacheComplete(cache, modelConfig)) {
        tensorFree(output);
        encoderLayerCacheFree(cache, modelConfig);
        return NULL;
    }

    return output;
}

void encoderLayerCacheFree (EncoderLayerCache *cache, ModelConfig *modelConfig) {
    if (!cache) return;

    if (cache->probabilities) {
        for (int h = 0; h < modelConfig->heads; h++) tensorFree(cache->probabilities[h]);
        motherMatrixReturn(cache->probabilities);
    }

    tensorFree(cache->Q), tensorFree(cache->K), tensorFree(cache->V), tensorFree(cache->concatenatedHeads);
    tensorFree(cache->firstResidualConnection), tensorFree(cache->x), tensorFree(cache->hidden);
    tensorFree(cache->leakyHidden), tensorFree(cache->secondResidualConnection);

    cache->probabilities = NULL;
    cache->Q = NULL, cache->K = NULL, cache->V = NULL, cache->concatenatedHeads = NULL;
    cache->firstResidualConnection = NULL, cache->x = NULL, cache->hidden = NULL;
    cache->leakyHidden = NULL, cache->secondResidualConnection = NULL;
}


Tensor *encoderStack (Tensor *input, Transformer *transformer, int numLayers, ModelConfig *modelConfig) {
    if (!input || !transformer) return NULL;

    Tensor *current = input;
    for (int i = 0; i < numLayers; i++) {
        Tensor *next = encoderLayerForward(current, &transformer->layers[i], modelConfig);
        if (i) tensorFree(current);
        if (!next) return NULL;
        current = next;
    }
    
    return current;
}


Tensor *meanPool (Tensor *input) {
    if (!input) return NULL;

    Tensor *output = tensorCreate(1, input->cols);
    if (!output) return NULL;

    for (int j = 0; j < input->cols; j++) {
        float tempSum = 0.0f;
        for (int i = 0; i < input->rows; i++)
            tempSum += input->data[i * input->cols + j];

        output->data[j] = tempSum / (float)input->rows; 
    }

    return output;
}

Tensor *classificationHead (Tensor *pooled, Tensor *classW, Tensor *classB) {
    Tensor *logits = multiply(pooled, classW);
    Tensor *biasedLogits = addBias(logits, classB);
    tensorFree(logits);

    Tensor *prob = softmax(biasedLogits);
    tensorFree(biasedLogits);

    return prob;
}