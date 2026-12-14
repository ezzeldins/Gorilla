#include <stdio.h>
#include "tensor.h"
#include "tests.h"

static void knownValues (void) {
    float ones[] = { 1,2,3, 1,2,3, 1,2,3 }, counting[] = { 1,2,3, 4,5,6, 7,8,9 }, signs[] = { -2, 3, -0.5f }, biasWeights[] = { 10, 20, 30 };
    Tensor *A = tensorCreate(3, 3), *B = tensorCreate(3, 3), *S = tensorCreate(1, 3), *bias = tensorCreate(1, 3);
    fill(A, ones, 9), fill(B, counting, 9), fill(S, signs, 3), fill(bias, biasWeights, 3);

    Tensor *C = add(A, B), *D = multiply(A, B), *E = transpose(D), *F = scale(E, 0.5f);
    Tensor *G = softmax(A), *H = layerNormalization(A), *L = leakyRelu(S, 0.01f), *O = addBias(A, bias);

    CHECK(C->data[0] == 2 && C->data[8] == 12);
    CHECK(D->data[0] == 30 && D->data[4] == 36 && D->data[8] == 42); // [1, 2, 3] x B
    CHECK(E->data[3] == 36 && F->data[3] == 18);
    CHECK_NEAR(G->data[0], 0.09003057, 1e-6), CHECK_NEAR(G->data[1], 0.24472847, 1e-6), CHECK_NEAR(G->data[2], 0.66524096, 1e-6);
    CHECK_NEAR(H->data[0], -1.2247357, 1e-5), CHECK_NEAR(H->data[1], 0, 1e-6), CHECK_NEAR(H->data[2], 1.2247357, 1e-5);
    CHECK_NEAR(L->data[0], -0.02, 1e-7), CHECK(L->data[1] == 3), CHECK_NEAR(L->data[2], -0.005, 1e-7);
    CHECK(O->data[0] == 11 && O->data[8] == 33);

    Tensor *all[] = { A, B, S, bias, C, D, E, F, G, H, L, O };
    for (int i = 0; i < 12; i++) tensorFree(all[i]);
}

// odd sizes run the NEON and the remainder loops, the big ones run on the thread pool
static void multiplyMatchesReference (void) {
    int shapes[][3] = { { 67, 45, 70 }, { 128, 64, 64 }, { 5, 3, 7 }, { 1, 64, 2 } };

    for (int s = 0; s < 4; s++) {
        Tensor *A = tensorCreate(shapes[s][0], shapes[s][1]), *B = tensorCreate(shapes[s][1], shapes[s][2]);
        Tensor *slow = tensorCreate(shapes[s][0], shapes[s][2]);
        randomFill(A, 1.0f), randomFill(B, 1.0f);

        for (int i = 0; i < A->rows; i++)
            for (int j = 0; j < B->cols; j++) {
                double sum = 0.0;
                for (int k = 0; k < A->cols; k++) sum += (double)A->data[i * A->cols + k] * B->data[k * B->cols + j];
                slow->data[i * slow->cols + j] = (float)sum;
            }

        Tensor *fast = multiply(A, B);
        CHECK(maxDifference(fast, slow) < 1e-5f);
        tensorFree(A), tensorFree(B), tensorFree(slow), tensorFree(fast);
    }
}

static void softmaxMatchesReference (void) {
    Tensor *scores = tensorCreate(300, 257); // 257 = NEON + remainder, 300 rows = thread pool
    randomFill(scores, 20.0f);
    Tensor *activated = softmax(scores);

    float worstValue = 0.0f, worstSum = 0.0f;
    for (int i = 0; i < scores->rows; i++) {
        float *row = &scores->data[i * scores->cols], *out = &activated->data[i * scores->cols];
        double maxValue = row[0], total = 0.0, sum = 0.0;
        for (int j = 1; j < scores->cols; j++) if (row[j] > maxValue) maxValue = row[j];
        for (int j = 0; j < scores->cols; j++) total += exp(row[j] - maxValue);

        for (int j = 0; j < scores->cols; j++)
            worstValue = worse(worstValue, fabsf(out[j] - (float)(exp(row[j] - maxValue) / total))), sum += out[j];
        worstSum = worse(worstSum, fabsf((float)sum - 1.0f));
    }

    CHECK(worstValue < 1e-6f && worstSum < 1e-5f);
    tensorFree(scores), tensorFree(activated);
}

static void failuresGiveNull (void) {
    Tensor *A = tensorCreate(2, 3), *B = tensorCreate(4, 5), *bias = tensorCreate(1, 7);
    randomFill(A, 1.0f), randomFill(B, 1.0f), randomFill(bias, 1.0f);

    printf("tensorTest: 3 shape errors are expected\n");
    CHECK(add(A, B) == NULL && multiply(A, B) == NULL && addBias(A, bias) == NULL);
    CHECK(add(NULL, A) == NULL && multiply(A, NULL) == NULL && transpose(NULL) == NULL && scale(NULL, 2) == NULL);
    CHECK(softmax(NULL) == NULL && leakyRelu(NULL, 0.01f) == NULL && layerNormalization(NULL) == NULL && addBias(NULL, bias) == NULL);

    tensorFree(A), tensorFree(B), tensorFree(bias);
}

void tensorTest (void) {
    knownValues();
    multiplyMatchesReference();
    softmaxMatchesReference();
    failuresGiveNull();
}
