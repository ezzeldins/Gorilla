#include <math.h>
#include<stdio.h>
#include "tensor.h"
#include "attention.h"
#include "motherMatrix.h"
#include "threadPool.h"

ModelConfig modelConfig = {
    .seqLen = SEQ_LEN,
    .dModel = D_MODEL,
    .heads  = NUM_HEADS,
    .dk = D_MODEL / NUM_HEADS, 
    .layers = NUM_LAYERS
};

Tensor* tensorSlice (Tensor *tensor, int colStart, int colEnd) {
    if (!tensor) return NULL;

    if (colStart < 0 || colEnd < colStart || colEnd > tensor->cols) {
        printf("tensorSlice: columns %d to %d don't fit %d columns\n", colStart, colEnd, tensor->cols);
        tensorErrorRaise();
        return NULL;
    }

    int numCols = colEnd - colStart;
    Tensor *slice = tensorCreate(tensor->rows, numCols);
    if (!slice) return NULL;

    for (int i = 0; i < tensor->rows; i++) {
        for (int j = colStart; j < colEnd; j++) {
            slice->data[i * numCols + (j - colStart)] = tensor->data[i * tensor->cols + j];
        }
    }
    return slice;
}

// every op gives a NULL for NULL, so a failure anywhere gives a NULL head (+ a NULL probability)
static Tensor *attention (Tensor *query, Tensor *key, Tensor *value, int dk, Tensor **probability) {
    Tensor *kt = transpose(key);
    Tensor *E = multiply(query, kt);
    tensorFree(kt);

    Tensor *scaled = scale(E, 1.0f / sqrt(dk));
    tensorFree(E);

    Tensor *softed = softmax(scaled);
    tensorFree(scaled);

    Tensor *scores = multiply(softed, value);
    if (probability) *probability = softed;
    else tensorFree(softed);

    return scores;
}

Tensor **multiHeadAttention (Tensor *query, Tensor *key, Tensor *value, ModelConfig *modelConfig) {
    return multiHeadAttentionCache(query, key, value, modelConfig, NULL);
}

typedef struct { Tensor *query, *key, *value, **heads, **probabilities; ModelConfig *modelConfig; } HeadsJob;

static void headsForward (void *context, int start, int end) {
    HeadsJob *job = context;
    Tensor *query = job->query, *key = job->key, *value = job->value, **heads = job->heads, **probabilities = job->probabilities;
    ModelConfig *modelConfig = job->modelConfig;
    int dHead = modelConfig->dModel / modelConfig->heads;

    for (int h = start; h < end; h++) {
        int colStart = h * dHead, colEnd = colStart + dHead;
        Tensor *q = tensorSlice(query, colStart, colEnd);
        Tensor *k = tensorSlice(key, colStart, colEnd);
        Tensor *v = tensorSlice(value, colStart, colEnd);
        heads[h] = attention(q, k, v, modelConfig->dk, probabilities ? &probabilities[h] : NULL);
        tensorFree(q); tensorFree(k); tensorFree(v);
    }
}

// NULL = no memory for the heads list, a single head can still be NULL: check them, or let tensorConcat do it
Tensor **multiHeadAttentionCache (Tensor *query, Tensor *key, Tensor *value, ModelConfig *modelConfig, Tensor **probabilities) {
    if (!query || !key || !value) return NULL;

    Tensor **heads = motherMatrixBorrow(sizeof(Tensor*) * modelConfig->heads);
    if (!heads) return NULL;

    for (int h = 0; h < modelConfig->heads; h++) {
        heads[h] = NULL;
        if (probabilities) probabilities[h] = NULL;
    }

    HeadsJob job = { query, key, value, heads, probabilities, modelConfig };

    if ((long)query->rows * query->rows < SMALL_HEADS) headsForward(&job, 0, modelConfig->heads);
    else threadPoolRun(headsForward, &job, modelConfig->heads);

    return heads;
}


Tensor *tensorConcat (Tensor **heads, ModelConfig *modelConfig) {
    if (!heads) return NULL;

    // one missing head = the result is wrong, so no result
    for (int h = 0; h < modelConfig->heads; h++) {
        if (!heads[h]) return NULL;

        if (heads[h]->rows != heads[0]->rows || heads[h]->cols != heads[0]->cols) {
            printf("tensorConcat: head %d is %d x %d, head 1 is %d x %d\n",
                   h + 1, heads[h]->rows, heads[h]->cols, heads[0]->rows, heads[0]->cols);
            tensorErrorRaise();
            return NULL;
        }
    }

    Tensor *result = tensorCreate(heads[0]->rows, heads[0]->cols * modelConfig->heads);
    if (!result) return NULL;

    for (int h = 0; h < modelConfig->heads; h++) {
        int hCols = heads[h]->cols;
        for (int i = 0; i < result->rows; i++)
		    for (int j = 0; j < hCols; j++)
                result->data[i * result->cols +  h * heads[h]->cols + j] = heads[h]->data[i * heads[h]->cols + j];
    }                                                                                                                          

    return result;
}
