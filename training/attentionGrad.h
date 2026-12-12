#pragma once
#include "tensor.h"

void singleHeadAttentionBackward (Tensor *Q, Tensor *K, Tensor *V, Tensor *dScores, Tensor *dQ, Tensor *dK, Tensor *dV, int d_k);
void singleHeadAttentionBackwardCache (Tensor *Q, Tensor *K, Tensor *V, Tensor *softed, Tensor *dScores, Tensor *dQ, Tensor *dK, Tensor *dV, int d_k);
