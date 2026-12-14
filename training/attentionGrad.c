#include <math.h>
#include "attentionGrad.h"
#include "attention.h"
#include "tensorGrad.h"

void singleHeadAttentionBackward (Tensor *Q, Tensor *K, Tensor *V, Tensor *dScores, Tensor *dQ, Tensor *dK, Tensor *dV, int d_k) {
    // no cache here, so compute the softmax again
    Tensor *Kt = transpose(K), *scores = multiply(Q, Kt);
    Tensor *scaledScores = scale(scores, 1.0f / sqrt(d_k)), *softed = softmax(scaledScores);

    singleHeadAttentionBackwardCache(Q, K, V, softed, dScores, dQ, dK, dV, d_k);

    tensorFree(Kt), tensorFree(scores), tensorFree(scaledScores), tensorFree(softed);
}

void singleHeadAttentionBackwardCache (Tensor *Q, Tensor *K, Tensor *V, Tensor *softed, Tensor *dScores, Tensor *dQ, Tensor *dK, Tensor *dV, int d_k) {
    if (!Q || !K || !V || !softed) return;

    // 1. K^T is needed again, DW it's small
    Tensor *Kt = transpose(K);
    float scale_factor = 1.0f / sqrt(d_k);


    multiplyBackwardB(softed, V, dScores);
    if (dV && V->grad) {
        for (int i = 0; i < dV->rows * dV->cols; i++)
            dV->data[i] += V->grad[i];
    }

    multiplyBackwardA(softed, V, dScores);
    Tensor *dSofted = tensorCopyGrad(softed);

    Tensor *scaledScores = tensorCreate(softed->rows, softed->cols); // only holds the gradient, its data is never read
    softmaxBackward(scaledScores, softed, dSofted);
    Tensor *dScaled = tensorCopyGrad(scaledScores);

    Tensor *dUnscaled = scale(dScaled, scale_factor);

    multiplyBackwardA(Q, Kt, dUnscaled), multiplyBackwardB(Q, Kt, dUnscaled);

    if (dQ && Q->grad) {
        for (int i = 0; i < dQ->rows * dQ->cols; i++)
            dQ->data[i] += Q->grad[i];
    }

    if (dK && Kt && Kt->grad) {
        for (int i = 0; i < dK->rows; i++)
            for (int j = 0; j < dK->cols; j++)
                dK->data[i * dK->cols + j] += Kt->grad[j * Kt->cols + i];
    }

    tensorFree(Kt), tensorFree(scaledScores);
    tensorFree(dSofted), tensorFree(dScaled), tensorFree(dUnscaled);
}
