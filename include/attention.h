#pragma once
#include "tensor.h"

typedef struct {
    int seqLen;
    int dModel;
    int heads;
    int layers;
    int dk;
} ModelConfig;


Tensor* tensorSlice(Tensor *tensor, int colStart, int colEnd);
Tensor **multiHeadAttentionCache(Tensor *query, Tensor *key, Tensor *value, ModelConfig *modelConfig, Tensor **probabilities);
Tensor *tensorConcat (Tensor **heads, ModelConfig *modelConfig);