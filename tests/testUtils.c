#include <stdio.h>
#include <stdlib.h>
#include "tests.h"

int checksRun = 0, checksFailed = 0;

void checkResult (int ok, const char *file, int line, const char *what) {
    checksRun++;
    if (ok) return;

    checksFailed++;
    printf("FAIL %s:%d  %s\n", file, line, what);
}

void randomDataFill (Tensor *tensor) {
    for (int i = 0; i < tensor->rows * tensor->cols; i++)
        tensor->data[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 0.2f;
}

void randomTransformerFill (Transformer *transformer, ModelConfig *modelConfig) {
    for (int i = 0; i < modelConfig->layers; i++) {
        randomDataFill(transformer->layers[i].W_Q), randomDataFill(transformer->layers[i].W_K);
        randomDataFill(transformer->layers[i].W_V), randomDataFill(transformer->layers[i].W_O);
        randomDataFill(transformer->layers[i].W1), randomDataFill(transformer->layers[i].W2);
        randomDataFill(transformer->layers[i].B1), randomDataFill(transformer->layers[i].B2);
    }

    for (int i = 0; i < transformer->classW->rows * transformer->classW->cols; i++)
        transformer->classW->data[i] = ((float)rand() / (float)RAND_MAX) * 0.1f;
    for (int i = 0; i < transformer->classB->cols; i++)
        transformer->classB->data[i] = 0.0f;
}

// biggest |a - b|, INFINITY if the shapes differ or one is NULL, NAN if a value is NAN
float maxDifference (Tensor *a, Tensor *b) {
    if (!a || !b || a->rows != b->rows || a->cols != b->cols) return INFINITY;

    float worst = 0.0f;
    for (int i = 0; i < a->rows * a->cols; i++) {
        float difference = fabsf(a->data[i] - b->data[i]);
        if (isnan(difference)) return NAN; // fails every check
        if (difference > worst) worst = difference;
    }

    return worst;
}
