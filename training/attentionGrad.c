#include <math.h>
#include <stddef.h>
#include "attentionGrad.h"
#include "attention.h"
#include "tensorGrad.h"

void singleHeadAttentionBackward (Tensor *Q, Tensor *K, Tensor *V, Tensor *dScores, Tensor *dQ, Tensor *dK, Tensor *dV, int d_k) {
    // no cache here, so compute the softmax again (a NULL anywhere ends as a NULL softed, the cache version counts it)
    Tensor *Kt = transpose(K), *scores = multiply(Q, Kt);
    Tensor *scaledScores = scale(scores, 1.0f / sqrt(d_k)), *softed = softmax(scaledScores);

    singleHeadAttentionBackwardCache(Q, K, V, softed, dScores, dQ, dK, dV, d_k);

    tensorFree(Kt), tensorFree(scores), tensorFree(scaledScores), tensorFree(softed);
}

void singleHeadAttentionBackwardCache (Tensor *Q, Tensor *K, Tensor *V, Tensor *softed, Tensor *dScores, Tensor *dQ, Tensor *dK, Tensor *dV, int d_k) {
    if (!Q || !K || !V || !softed || !dScores) {
        tensorErrorRaise();
        return;
    }

    // 1. K^T is needed again, DW it's small
    Tensor *Kt = transpose(K);
    Tensor *dSofted = NULL, *scaledScores = NULL, *dScaled = NULL, *dUnscaled = NULL;
    float scale_factor = 1.0f / sqrt(d_k);
    if (!Kt) goto cleanup;

    multiplyBackwardB(softed, V, dScores);
    if (!V->grad) goto cleanup;
    if (dV) {
        for (int i = 0; i < dV->rows * dV->cols; i++)
            dV->data[i] += V->grad[i];
    }

    dSofted = tensorCreate(softed->rows, softed->cols);
    multiplyBackwardA(softed, V, dScores);
    if (!dSofted || !softed->grad) goto cleanup;
    for (int i = 0; i < softed->rows * softed->cols; i++)
        dSofted->data[i] = softed->grad[i];

    scaledScores = tensorCreate(softed->rows, softed->cols); // only holds the gradient, its data is never read
    dScaled = tensorCreate(softed->rows, softed->cols);
    if (!scaledScores || !dScaled) goto cleanup;

    softmaxBackward(scaledScores, softed, dSofted);
    if (!scaledScores->grad) goto cleanup;
    for (int i = 0; i < dScaled->rows * dScaled->cols; i++)
        dScaled->data[i] = scaledScores->grad[i];

    dUnscaled = scale(dScaled, scale_factor);
    if (!dUnscaled) goto cleanup;

    multiplyBackwardA(Q, Kt, dUnscaled), multiplyBackwardB(Q, Kt, dUnscaled);

    if (dQ && Q->grad) {
        for (int i = 0; i < dQ->rows * dQ->cols; i++)
            dQ->data[i] += Q->grad[i];
    }

    if (dK && Kt->grad) {
        for (int i = 0; i < dK->rows; i++)
            for (int j = 0; j < dK->cols; j++)
                dK->data[i * dK->cols + j] += Kt->grad[j * Kt->cols + i];
    }

cleanup:
    tensorFree(Kt), tensorFree(scaledScores);
    tensorFree(dSofted), tensorFree(dScaled), tensorFree(dUnscaled);
}
