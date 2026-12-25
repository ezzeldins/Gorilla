#pragma once
#include "tensor.h"
#include "attention.h"
#include "encoder.h"

void classificationHeadBackward (Tensor *pooled, Tensor *classW, Tensor *classB, Tensor *dLogits);
Tensor *meanPoolBackward (Tensor *input, Tensor *dPooled);
Tensor *encoderLayerBackwardCache (Tensor *input, EncoderLayer *layer, EncoderLayerCache *cache, Tensor *dOutput, ModelConfig *modelConfig);
Tensor *encoderStackBackwardCache (Tensor **layerInputs, EncoderLayerCache *caches, Transformer *transformer, int numLayers, Tensor *dOutput, ModelConfig *modelConfig);
