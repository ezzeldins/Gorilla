#include "tensor.h"
#include "attention.h"
#include "motherMatrix.h"
#include "tests.h"

extern ModelConfig modelConfig;

static float headError (Tensor *Q, Tensor *K, Tensor *V, int head, Tensor *output, Tensor *probabilities) {
    int T = Q->rows, dk = modelConfig.dk, column = head * dk;
    float worst = 0.0f;

    for (int i = 0; i < T; i++) {
        double weights[80], maxScore = -INFINITY, total = 0.0;
        for (int j = 0; j < T; j++) {
            weights[j] = 0.0;
            for (int c = 0; c < dk; c++) weights[j] += (double)Q->data[i * Q->cols + column + c] * K->data[j * K->cols + column + c];
            weights[j] /= sqrt(dk);
            if (weights[j] > maxScore) maxScore = weights[j];
        }
        for (int j = 0; j < T; j++) weights[j] = exp(weights[j] - maxScore), total += weights[j];

        for (int j = 0; j < T; j++) worst = worse(worst, fabsf(probabilities->data[i * T + j] - (float)(weights[j] / total)));
        for (int c = 0; c < dk; c++) {
            double expected = 0.0;
            for (int j = 0; j < T; j++) expected += weights[j] / total * V->data[j * V->cols + column + c];
            worst = worse(worst, fabsf(output->data[i * dk + c] - (float)expected));
        }
    }

    return worst;
}

static void attentionMatches (int T) { // T up to 80
    Tensor *Q = tensorCreate(T, modelConfig.dModel), *K = tensorCreate(T, modelConfig.dModel), *V = tensorCreate(T, modelConfig.dModel);
    randomFill(Q, 2.0f), randomFill(K, 2.0f), randomFill(V, 2.0f);

    Tensor **probabilities = motherMatrixBorrow(sizeof(Tensor*) * modelConfig.heads);
    Tensor **heads = multiHeadAttentionCache(Q, K, V, &modelConfig, probabilities);
    Tensor *concat = tensorConcat(heads, &modelConfig);

    float worst = 0.0f;
    int placed = 1;
    for (int h = 0; h < modelConfig.heads; h++) {
        worst = worse(worst, headError(Q, K, V, h, heads[h], probabilities[h]));
        for (int i = 0; i < T * modelConfig.dk; i++) // head h goes to columns h * dk and on
            placed = placed && concat->data[(i / modelConfig.dk) * concat->cols + h * modelConfig.dk + i % modelConfig.dk] == heads[h]->data[i];
    }
    CHECK(worst < 1e-5f);
    CHECK(placed);

    Tensor *saved = heads[1];
    heads[1] = NULL;
    CHECK(tensorConcat(heads, &modelConfig) == NULL); // a missing head = no result, not a result with a hole
    heads[1] = saved;

    for (int h = 0; h < modelConfig.heads; h++) tensorFree(heads[h]), tensorFree(probabilities[h]);
    motherMatrixReturn(heads), motherMatrixReturn(probabilities);
    tensorFree(Q), tensorFree(K), tensorFree(V), tensorFree(concat);
}

void attentionTest (void) {
    attentionMatches(5);
    attentionMatches(80); // 80 x 80 > SMALL_HEADS: heads on the thread pool
}
