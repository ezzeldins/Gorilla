#include <stdlib.h>
#include <stdio.h>
#include "tensor.h"
#include "attention.h"
#include "tests.h"
#include "motherMatrix.h"

extern ModelConfig modelConfig;

static float headDifference (Tensor *Q, Tensor *K, Tensor *V, int head, Tensor *output, Tensor *probabilities, int dk) {
    int T = Q->rows, colStart = head * dk;
    double *weights = malloc(sizeof(double) * T);
    float worst = 0.0f;

    for (int i = 0; i < T; i++) {
        double maxScore = -INFINITY, total = 0.0;
        for (int j = 0; j < T; j++) {
            double score = 0.0;
            for (int c = 0; c < dk; c++) score += (double)Q->data[i * Q->cols + colStart + c] * K->data[j * K->cols + colStart + c];
            weights[j] = score / sqrt(dk);
            if (weights[j] > maxScore) maxScore = weights[j];
        }
        for (int j = 0; j < T; j++) weights[j] = exp(weights[j] - maxScore), total += weights[j];

        for (int j = 0; j < T; j++) {
            float difference = fabsf(probabilities->data[i * T + j] - (float)(weights[j] / total));
            if (isnan(difference)) difference = INFINITY;
            if (difference > worst) worst = difference;
        }

        for (int c = 0; c < dk; c++) {
            double expected = 0.0;
            for (int j = 0; j < T; j++) expected += weights[j] / total * V->data[j * V->cols + colStart + c];

            float difference = fabsf(output->data[i * output->cols + c] - (float)expected);
            if (isnan(difference)) difference = INFINITY;
            if (difference > worst) worst = difference;
        }
    }

    free(weights);
    return worst;
}

static void attentionMatches (int T) {
    Tensor *Q = tensorCreate(T, modelConfig.dModel), *K = tensorCreate(T, modelConfig.dModel), *V = tensorCreate(T, modelConfig.dModel);
    for (int i = 0; i < T * modelConfig.dModel; i++) // bigger values = sharper softmax, a better test
        Q->data[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 4.0f,
        K->data[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 4.0f,
        V->data[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 4.0f;

    Tensor **probabilities = motherMatrixBorrow(sizeof(Tensor*) * modelConfig.heads);
    Tensor **heads = multiHeadAttentionCache(Q, K, V, &modelConfig, probabilities);

    for (int h = 0; h < modelConfig.heads; h++) {
        CHECK(heads[h] && heads[h]->rows == T && heads[h]->cols == modelConfig.dk);
        CHECK(probabilities[h] && probabilities[h]->rows == T && probabilities[h]->cols == T);
        CHECK(headDifference(Q, K, V, h, heads[h], probabilities[h], modelConfig.dk) < 1e-5f);
    }

    Tensor *concat = tensorConcat(heads, &modelConfig);
    CHECK(concat && concat->rows == T && concat->cols == modelConfig.dModel);
    int placed = 1;
    for (int h = 0; h < modelConfig.heads; h++)
        for (int i = 0; i < T; i++)
            for (int c = 0; c < modelConfig.dk; c++)
                placed = placed && concat->data[i * concat->cols + h * modelConfig.dk + c] == heads[h]->data[i * modelConfig.dk + c];
    CHECK(placed);

    Tensor *saved = heads[1];
    heads[1] = NULL;
    CHECK(tensorConcat(heads, &modelConfig) == NULL);
    heads[1] = saved;

    for (int h = 0; h < modelConfig.heads; h++) tensorFree(heads[h]), tensorFree(probabilities[h]);
    motherMatrixReturn(heads), motherMatrixReturn(probabilities);
    tensorFree(Q), tensorFree(K), tensorFree(V), tensorFree(concat);
}

void attentionTest (void) {
    attentionMatches(5);
    attentionMatches(80); 
}