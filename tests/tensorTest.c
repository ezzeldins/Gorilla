#include <stdio.h>
#include <stdlib.h>
#include "tensor.h"
#include "motherMatrix.h"
#include "tests.h"

// plain triple loop, no tiles, no NEON, no threads: the answer to compare with
static Tensor *multiplyReference (Tensor *A, Tensor *B) {
    Tensor *C = tensorCreate(A->rows, B->cols);
    for (int i = 0; i < A->rows; i++)
        for (int j = 0; j < B->cols; j++) {
            double sum = 0.0;
            for (int k = 0; k < A->cols; k++) sum += (double)A->data[i * A->cols + k] * B->data[k * B->cols + j];
            C->data[i * C->cols + j] = (float)sum;
        }

    return C;
}

static void knownValues (void) {
    float weights1[] = {
        1,2,3,
        1,2,3,
        1,2,3
    };

    float weights2[] = {
        1,2,3,
        4,5,6,
        7,8,9
    };

    Tensor *A = tensorCreate(3,3), *B = tensorCreate(3,3);
    fill(A, weights1, 9), fill(B, weights2, 9);

    Tensor *C = add(A, B);
    CHECK_NEAR(C->data[0], 2.0f, 0.0f), CHECK_NEAR(C->data[8], 12.0f, 0.0f);

    Tensor *D = multiply(A, B); // every row = [1, 2, 3] x B = [30, 36, 42]
    CHECK_NEAR(D->data[0], 30.0f, 0.0f), CHECK_NEAR(D->data[4], 36.0f, 0.0f), CHECK_NEAR(D->data[8], 42.0f, 0.0f);

    Tensor *E = transpose(D);
    CHECK(E->rows == 3 && E->cols == 3);
    CHECK_NEAR(E->data[1 * 3 + 0], 36.0f, 0.0f);

    Tensor *F = scale(E, 0.5f);
    CHECK_NEAR(F->data[1 * 3 + 0], 18.0f, 0.0f);

    Tensor *G = softmax(A); // softmax [1, 2, 3]
    CHECK_NEAR(G->data[0], 0.09003057f, 1e-6), CHECK_NEAR(G->data[1], 0.24472847f, 1e-6), CHECK_NEAR(G->data[2], 0.66524096f, 1e-6);

    Tensor *H = layerNormalization(A); // mean 2, variance 2/3: [-1.2247, 0, 1.2247]
    CHECK_NEAR(H->data[0], -1.2247357f, 1e-5), CHECK_NEAR(H->data[1], 0.0f, 1e-6), CHECK_NEAR(H->data[2], 1.2247357f, 1e-5);

    float leakyWeights[] = { -2, 3, -0.5f, 0, 4 };
    Tensor *leakyIn = tensorCreate(1, 5);
    fill(leakyIn, leakyWeights, 5);
    Tensor *leakyOut = leakyRelu(leakyIn, 0.01f);
    CHECK_NEAR(leakyOut->data[0], -0.02f, 1e-7), CHECK_NEAR(leakyOut->data[1], 3.0f, 0.0f);
    CHECK_NEAR(leakyOut->data[2], -0.005f, 1e-7), CHECK_NEAR(leakyOut->data[4], 4.0f, 0.0f);

    float biasWeights[] = { 10, 20, 30 };
    Tensor *bias = tensorCreate(1, 3);
    fill(bias, biasWeights, 3);
    Tensor *biased = addBias(A, bias);
    CHECK_NEAR(biased->data[0], 11.0f, 0.0f), CHECK_NEAR(biased->data[8], 33.0f, 0.0f);

    tensorFree(A), tensorFree(B), tensorFree(C), tensorFree(D), tensorFree(E), tensorFree(F), tensorFree(G), tensorFree(H);
    tensorFree(leakyIn), tensorFree(leakyOut), tensorFree(bias), tensorFree(biased);
}

static void bigMultiply (void) {
    int shapes[][3] = { { 67, 45, 70 }, { 128, 64, 64 }, { 5, 3, 7 }, { 1, 64, 2 } };

    for (int s = 0; s < 4; s++) {
        Tensor *A = tensorCreate(shapes[s][0], shapes[s][1]), *B = tensorCreate(shapes[s][1], shapes[s][2]);
        randomDataFill(A), randomDataFill(B);

        Tensor *fast = multiply(A, B), *slow = multiplyReference(A, B);
        CHECK(maxDifference(fast, slow) < 1e-5f);

        tensorFree(A), tensorFree(B), tensorFree(fast), tensorFree(slow);
    }
}

static void bigSoftmax (void) {
    Tensor *scores = tensorCreate(300, 257); 
    for (int i = 0; i < scores->rows * scores->cols; i++)
        scores->data[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 40.0f;

    Tensor *activated = softmax(scores);
    float worstSum = 0.0f, worstValue = 0.0f;

    for (int i = 0; i < scores->rows; i++) {
        double maxValue = scores->data[i * scores->cols], total = 0.0, sum = 0.0;
        for (int j = 1; j < scores->cols; j++)
            if (scores->data[i * scores->cols + j] > maxValue) maxValue = scores->data[i * scores->cols + j];
        for (int j = 0; j < scores->cols; j++) total += exp(scores->data[i * scores->cols + j] - maxValue);

        for (int j = 0; j < scores->cols; j++) {
            double expected = exp(scores->data[i * scores->cols + j] - maxValue) / total;
            float difference = fabsf(activated->data[i * scores->cols + j] - (float)expected);
            if (isnan(difference)) worstValue = INFINITY; // NAN must fail the check
            else if (difference > worstValue) worstValue = difference;
            sum += activated->data[i * scores->cols + j];
        }

        float sumError = fabsf((float)sum - 1.0f);
        if (isnan(sumError)) worstSum = INFINITY;
        else if (sumError > worstSum) worstSum = sumError;
    }

    CHECK(worstSum < 1e-5f);
    CHECK(worstValue < 1e-6f);

    tensorFree(scores), tensorFree(activated);
}

static void errorsGiveNull (void) {
    Tensor *A = tensorCreate(2, 3), *B = tensorCreate(4, 5), *bias = tensorCreate(1, 7);
    randomDataFill(A), randomDataFill(B), randomDataFill(bias);

    printf("tensorTest: the next 4 error messages are expected\n");
    long errorsBefore = tensorErrors();
    CHECK(add(A, B) == NULL);
    CHECK(multiply(A, B) == NULL);
    CHECK(addBias(A, bias) == NULL);
    CHECK(tensorCreate(-1, 3) == NULL);
    CHECK(tensorErrors() == errorsBefore + 4);

    errorsBefore = tensorErrors();
    CHECK(add(NULL, A) == NULL), CHECK(multiply(A, NULL) == NULL), CHECK(transpose(NULL) == NULL);
    CHECK(scale(NULL, 2.0f) == NULL), CHECK(softmax(NULL) == NULL), CHECK(leakyRelu(NULL, 0.01f) == NULL);
    CHECK(layerNormalization(NULL) == NULL), CHECK(addBias(NULL, bias) == NULL);
    CHECK(tensorErrors() == errorsBefore);

    errorsBefore = tensorErrors();
    motherMatrixFailAfter(1);
    CHECK(tensorCreate(2, 2) == NULL);
    CHECK(!motherMatrixFailPending());
    CHECK(tensorErrors() == errorsBefore + 1);

    tensorFree(A), tensorFree(B), tensorFree(bias);
}

void tensorTest (void) {
    knownValues();
    bigMultiply();
    bigSoftmax();
    errorsGiveNull();
}
