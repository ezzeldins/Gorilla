#pragma once
#include "tensor.h"

void singleHeadAttentionBackwardCache (Tensor *Q, Tensor *K, Tensor *V, Tensor *softed, Tensor *dScores, Tensor *dQ, Tensor *dK, Tensor *dV, int d_k);
