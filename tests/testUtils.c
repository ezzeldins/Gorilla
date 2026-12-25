#include <stdio.h>
#include <stdlib.h>
#include "tests.h"

int checksRun = 0, checksFailed = 0;
ModelConfig modelConfig = { .seqLen = 1024, .dModel = 64, .heads = 4, .layers = 6, .dk = 16 };
ModelConfig smallConfig = { .seqLen = 5, .dModel = 8, .heads = 2, .layers = 2, .dk = 4 };

void checkResult (int ok, const char *file, int line, const char *what) {
    checksRun++;
    if (!ok) checksFailed++, printf("FAIL %s:%d  %s\n", file, line, what);
}

void randomFill (Tensor *tensor, float range) {
    for (int i = 0; i < tensor->rows * tensor->cols; i++)
        tensor->data[i] = ((float)rand() / (float)RAND_MAX * 2.0f - 1.0f) * range;
}

void randomModel (Transformer *transformer, ModelConfig *modelConfig, float range) {
    for (int i = 0; i < modelConfig->layers; i++) {
        EncoderLayer *layer = &transformer->layers[i];
        randomFill(layer->W_Q, range), randomFill(layer->W_K, range), randomFill(layer->W_V, range), randomFill(layer->W_O, range);
        randomFill(layer->W1, range), randomFill(layer->W2, range), randomFill(layer->B1, range), randomFill(layer->B2, range);
    }
    randomFill(transformer->classW, range), randomFill(transformer->classB, range);
}

float worse (float worst, float difference) {
    return difference > worst || isnan(difference) ? difference : worst;
}

float maxDifference (Tensor *a, Tensor *b) {
    if (!a || !b || a->rows != b->rows || a->cols != b->cols) return INFINITY;

    float worst = 0.0f;
    for (int i = 0; i < a->rows * a->cols; i++) worst = worse(worst, fabsf(a->data[i] - b->data[i]));
    return worst;
}
