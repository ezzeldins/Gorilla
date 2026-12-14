#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#if !defined(FORCE_SCALAR) && defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#endif
#include "tensor.h"
#include "motherMatrix.h"
#include "threadPool.h"

#define TENSOR_HEADER_SIZE (((sizeof(Tensor) + MOTHER_ALIGNMENT - 1) / MOTHER_ALIGNMENT) * MOTHER_ALIGNMENT)

static long errors = 0;
static pthread_mutex_t errorsLock = PTHREAD_MUTEX_INITIALIZER; // worker threads can fail too

void tensorErrorRaise (void) {
	pthread_mutex_lock(&errorsLock);
	errors++;
	pthread_mutex_unlock(&errorsLock);
}

long tensorErrors (void) {
	pthread_mutex_lock(&errorsLock);
	long count = errors;
	pthread_mutex_unlock(&errorsLock);
	return count + motherMatrixFailures();
}

Tensor *tensorCreate (int rows, int cols) {
	if (rows < 0 || cols < 0) {
		printf("tensorCreate: bad shape %d x %d\n", rows, cols);
		tensorErrorRaise();
		return NULL;
	}

	Tensor *newMatrix = motherMatrixBorrow(TENSOR_HEADER_SIZE + (size_t)rows * cols * sizeof(float));
	if (newMatrix == NULL) return NULL;

	newMatrix->rows = rows, newMatrix->cols = cols;
	newMatrix->data = (float *)((char *)newMatrix + TENSOR_HEADER_SIZE);
	newMatrix->grad = NULL;

	return newMatrix;
}

void tensorFree (Tensor *matrix) {
	if (!matrix) return;

	if (matrix->grad) motherMatrixReturn(matrix->grad);
	motherMatrixReturn(matrix);
}

void fill (Tensor *matrix, float *weights, int totalSize) {
	if (!matrix || !weights) {
		tensorErrorRaise();
		return;
	}

	int totalCapacity = matrix->rows * matrix->cols;

	if (totalCapacity != totalSize) {
		printf("the total size of weights doesn't fit the matrix capacity\n");
		tensorErrorRaise();
		return;
	}

	for (int i = 0; i < matrix->rows; i++)
		for (int j = 0; j < matrix->cols; j++)
			matrix->data[i * matrix->cols + j] = weights[i * matrix->cols + j];
}


Tensor *add (Tensor *matrix1, Tensor *matrix2) {
	if (!matrix1 || !matrix2) return NULL;

	if (matrix1->rows != matrix2->rows || matrix1->cols != matrix2->cols) {
		printf("To add two matrices, they must have the exact same dimensions\n");
		tensorErrorRaise();
		return NULL;
	}

	Tensor *MatrixSum = tensorCreate(matrix1->rows, matrix1->cols);
	if (!MatrixSum) return NULL;

	for (int i = 0; i < matrix1->rows; i++)
		for (int j = 0; j < matrix1->cols; j++)
			MatrixSum->data[i * matrix1->cols + j] = matrix1->data[i * matrix1->cols + j] + matrix2->data[i * matrix1->cols + j];
	
	return MatrixSum;
}

Tensor *addBias (Tensor *matrix, Tensor *bias) {
    if (!matrix || !bias) return NULL;

    if (bias->rows != 1 || matrix->cols != bias->cols) {
        printf("Bias must be shape (1, %d) to match matrix columns !\n", matrix->cols);
        tensorErrorRaise();
        return NULL;
    }

    Tensor *result = tensorCreate(matrix->rows, matrix->cols);
    if (!result) return NULL;

    for (int i = 0; i < matrix->rows; i++) 
        for (int j = 0; j < matrix->cols; j++)
            result->data[i * matrix->cols + j] = matrix->data[i * matrix->cols + j] + bias->data[j];

    return result;
}

typedef struct { Tensor *matrix1, *matrix2, *matrixDot; } MultiplyJob;

#define TILE 32

static void multiplyRows (void *context, int start, int end) { // start, end = tiles of 32 rows
	MultiplyJob *job = context;
	Tensor *matrix1 = job->matrix1, *matrix2 = job->matrix2, *matrixDot = job->matrixDot;

	for (int ii = start * TILE; ii < matrix1->rows && ii < end * TILE; ii += TILE) {
		for (int kk = 0; kk < matrix1->cols; kk += TILE) {
			for (int jj = 0; jj < matrix2->cols; jj += TILE) {

				int iEnd = (ii + TILE < matrix1->rows) ? ii + TILE : matrix1->rows;
				int kEnd = (kk + TILE < matrix1->cols) ? kk + TILE : matrix1->cols;
				int jEnd = (jj + TILE < matrix2->cols) ? jj + TILE : matrix2->cols;

#if !defined(FORCE_SCALAR) && defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
				int i = ii;
				for (; i <= iEnd - 4; i += 4) {
					int j = jj;
					for (; j <= jEnd - 4; j += 4) {
						float32x4_t c0 = vld1q_f32(&matrixDot->data[(i + 0) * matrixDot->cols + j]);
						float32x4_t c1 = vld1q_f32(&matrixDot->data[(i + 1) * matrixDot->cols + j]);
						float32x4_t c2 = vld1q_f32(&matrixDot->data[(i + 2) * matrixDot->cols + j]);
						float32x4_t c3 = vld1q_f32(&matrixDot->data[(i + 3) * matrixDot->cols + j]);

						for (int k = kk; k < kEnd; k++) {
							float32x4_t vb = vld1q_f32(&matrix2->data[k * matrix2->cols + j]);
							c0 = vfmaq_n_f32(c0, vb, matrix1->data[(i + 0) * matrix1->cols + k]);
							c1 = vfmaq_n_f32(c1, vb, matrix1->data[(i + 1) * matrix1->cols + k]);
							c2 = vfmaq_n_f32(c2, vb, matrix1->data[(i + 2) * matrix1->cols + k]);
							c3 = vfmaq_n_f32(c3, vb, matrix1->data[(i + 3) * matrix1->cols + k]);
						}

						vst1q_f32(&matrixDot->data[(i + 0) * matrixDot->cols + j], c0);
						vst1q_f32(&matrixDot->data[(i + 1) * matrixDot->cols + j], c1);
						vst1q_f32(&matrixDot->data[(i + 2) * matrixDot->cols + j], c2);
						vst1q_f32(&matrixDot->data[(i + 3) * matrixDot->cols + j], c3);
					}
					// Remainder loop for j — not dead code. Only skipped when jEnd - jj is a multiple of 4.
					for (; j < jEnd; j++) {
						for (int r_idx = 0; r_idx < 4; r_idx++) {
							float sum = 0.0f;
							for (int k = kk; k < kEnd; k++)
								sum += matrix1->data[(i + r_idx) * matrix1->cols + k] * matrix2->data[k * matrix2->cols + j];
							matrixDot->data[(i + r_idx) * matrixDot->cols + j] += sum;
						}
					}
				}
				// Remainder loop for i — not dead code. Only skipped when iEnd - ii is a multiple of 4.
				for (; i < iEnd; i++) {
					for (int k = kk; k < kEnd; k++) {
						float r = matrix1->data[i * matrix1->cols + k];
						for (int j = jj; j < jEnd; j++)
							matrixDot->data[i * matrixDot->cols + j] += r * matrix2->data[k * matrix2->cols + j];
					}
				}
#else
				for (int i = ii; i < iEnd; i++) {
					for (int k = kk; k < kEnd; k++) {
						float r = matrix1->data[i * matrix1->cols + k];
						for (int j = jj; j < jEnd; j++)
							matrixDot->data[i * matrixDot->cols + j] += r * matrix2->data[k * matrix2->cols + j];
					}
				}
#endif

			}
		}
	}
}

Tensor *multiply (Tensor *matrix1, Tensor *matrix2) {
	if (!matrix1 || !matrix2) return NULL;

	if (matrix1->cols != matrix2->rows) {
		printf("To multiply two matrices, matrix1->cols has to equal matrix2->rows\n");
		tensorErrorRaise();
		return NULL;
	}

	Tensor *matrixDot = tensorCreate(matrix1->rows, matrix2->cols);
	if (!matrixDot) return NULL;
	for (int i = 0; i < matrixDot->rows * matrixDot->cols; i++) matrixDot->data[i] = 0.0f;

	MultiplyJob job = { matrix1, matrix2, matrixDot };
	int tiles = (matrix1->rows + TILE - 1) / TILE;
	if ((long)matrix1->rows * matrix1->cols * matrix2->cols < SMALL_WORK) multiplyRows(&job, 0, tiles);
	else threadPoolRun(multiplyRows, &job, tiles);

	return matrixDot;
}

Tensor *transpose (Tensor *matrix) {
	if (!matrix) return NULL;

	Tensor *transposed = tensorCreate(matrix->cols, matrix->rows);
	if (!transposed) return NULL;

	for (int i = 0; i < transposed->cols; i++)
		for (int j = 0; j < transposed->rows; j++)
			transposed->data[j * transposed->cols + i] = matrix->data[i * matrix->cols + j];

	return transposed;
}

Tensor *scale (Tensor *matrix, float scale) {
	if (!matrix) return NULL;

	Tensor *scaled = tensorCreate(matrix->rows, matrix->cols);
	if (!scaled) return NULL;
	
	for (int i = 0; i < matrix->rows; i++)
		for (int j = 0; j < matrix->cols; j++)
			scaled->data[i * scaled->cols + j] = scale * matrix->data[i * matrix->cols + j];

	return scaled;
}

#if !defined(FORCE_SCALAR) && defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
static inline float32x4_t expNeon (float32x4_t x) {
	uint32x4_t tooSmall = vcltq_f32(x, vdupq_n_f32(-87.3365447505f));
	x = vmaxq_f32(x, vdupq_n_f32(-87.3365447505f));

	float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
	float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
	r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));

	float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
	p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
	p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
	p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
	p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
	p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
	float32x4_t expR = vaddq_f32(vfmaq_f32(r, vmulq_f32(r, r), p), vdupq_n_f32(1.0f)); // exp(r) = 1 + r + r ^ 2 * p

	int32x4_t powerOfTwo = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23); // 2^n = n in the exponent bits
	return vbslq_f32(tooSmall, vdupq_n_f32(0.0f), vmulq_f32(expR, vreinterpretq_f32_s32(powerOfTwo)));
}
#endif

typedef struct { Tensor *matrix, *activated; } SoftmaxJob;

static void softmaxRows (void *context, int start, int end) {
	SoftmaxJob *job = context;
	Tensor *matrix = job->matrix, *activated = job->activated;

	for (int i = start; i < end; i++) {
#if !defined(FORCE_SCALAR) && defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
		float maxVal = matrix->data[i * matrix->cols];
		float32x4_t vmax = vdupq_n_f32(maxVal);
		int j = 0;
		for (; j <= matrix->cols - 4; j += 4) {
			float32x4_t vx = vld1q_f32(&matrix->data[i * matrix->cols + j]);
			vmax = vmaxq_f32(vmax, vx);
		}
		maxVal = vmaxvq_f32(vmax);
		// Remainder loop — not dead code. Only skipped when matrix->cols is a multiple of 4.
		for (; j < matrix->cols; j++)
			if (matrix->data[i * matrix->cols + j] > maxVal) maxVal = matrix->data[i * matrix->cols + j];

		float32x4_t vmaxRow = vdupq_n_f32(maxVal), vsum = vdupq_n_f32(0.0f);
		for (j = 0; j <= matrix->cols - 4; j += 4) {
			float32x4_t ve = expNeon(vsubq_f32(vld1q_f32(&matrix->data[i * matrix->cols + j]), vmaxRow));
			vst1q_f32(&activated->data[i * activated->cols + j], ve);
			vsum = vaddq_f32(vsum, ve); // 4 sums at once, one long chain of adds was slow
		}

		float dominator = vaddvq_f32(vsum);
		for (; j < matrix->cols; j++) {
			float e = (float)exp(matrix->data[i * matrix->cols + j] - maxVal);
			activated->data[i * activated->cols + j] = e;
			dominator += e;
		}

		float invDominator = 1.0f / dominator;
		float32x4_t vinv = vdupq_n_f32(invDominator);
		j = 0;
		for (; j <= matrix->cols - 4; j += 4) {
			float32x4_t ve = vld1q_f32(&activated->data[i * activated->cols + j]);
			vst1q_f32(&activated->data[i * activated->cols + j], vmulq_f32(ve, vinv));
		}
		for (; j < matrix->cols; j++)
			activated->data[i * activated->cols + j] *= invDominator;
#else
		float maxVal = matrix->data[i * matrix->cols];
		for (int j = 0; j < matrix->cols; j++)
			if (matrix->data[i * matrix->cols + j] > maxVal) maxVal = matrix->data[i * matrix->cols + j];
		
		float dominator = 0;
		for (int j = 0; j < matrix->cols; j++)
			dominator += exp(matrix->data[i * matrix->cols + j] - maxVal);

		for (int j = 0; j < matrix->cols; j++)
			activated->data[i * activated->cols + j] = exp(matrix->data[i * matrix->cols + j] - maxVal) / dominator;
#endif
	}
}

Tensor *softmax (Tensor *matrix) {
	if (!matrix) return NULL;

	Tensor *activated = tensorCreate(matrix->rows, matrix->cols);
	if (!activated) return NULL;
	SoftmaxJob job = { matrix, activated };

	if ((long)matrix->rows * matrix->cols < SMALL_WORK) softmaxRows(&job, 0, matrix->rows);
	else threadPoolRun(softmaxRows, &job, matrix->rows);

	return activated;
}

Tensor *leakyRelu (Tensor *matrix, float alpha) {
	if (!matrix) return NULL;

	Tensor *activated = tensorCreate(matrix->rows, matrix->cols);
	if (!activated) return NULL;

	for (int i = 0; i < matrix->rows; i++) {
#if !defined(FORCE_SCALAR) && defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
		int j = 0;
		for (; j <= matrix->cols - 4; j += 4) {
			float32x4_t vx = vld1q_f32(&matrix->data[i * matrix->cols + j]);
			float32x4_t vscaled = vmulq_n_f32(vx, alpha);
			float32x4_t vout = vmaxq_f32(vx, vscaled);
			vst1q_f32(&activated->data[i * activated->cols + j], vout);
		}
		/* Remainder loop (not dead code): only skipped when the dimension is a multiple of 4 
		(true for current D_MODEL/d_ff, not guaranteed generally) */
		for (; j < matrix->cols; j++) {
			float value = matrix->data[i * matrix->cols + j];
			activated->data[i * activated->cols + j] = value > 0 ? value : alpha * value;
		}
#else
		for (int j = 0; j < matrix->cols; j++) {
			float value = matrix->data[i * matrix->cols + j];
			activated->data[i * activated->cols + j] = value > 0 ? value : alpha * value;
		}
#endif
	}

	return activated;
}

Tensor *layerNormalization (Tensor *matrix) {
	if (!matrix) return NULL;

	Tensor *normalized = tensorCreate(matrix->rows, matrix->cols);
	if (!normalized) return NULL;

	for (int i = 0; i < matrix->rows; i++) {
    	float mean = 0, variance = 0;

		for (int j = 0; j < matrix->cols; j++)
			mean += matrix->data[i * matrix->cols + j];
		mean /= matrix->cols;

		for (int j = 0; j < matrix->cols; j++)
			variance += pow(matrix->data[i * matrix->cols + j] - mean, 2);
		variance /= matrix->cols;

		float std = sqrt(variance + 1e-5f); // 1e-5f prevents division by zero, and it's called epsilon

		for (int j = 0; j < matrix->cols; j++)
			normalized->data[i * matrix->cols + j] = (matrix->data[i * matrix->cols + j] - mean) / std;
	}

	return normalized;
}
	
void tensorPrint (Tensor *matrix) {
	if (!matrix) {
		printf("Matrix: NULL\n");
		return;
	}

	printf("Matrix Dimensions: %d x %d\n", matrix->rows, matrix->cols);
	for (int i = 0; i < matrix->rows; i++) {
		for (int j = 0; j < matrix->cols; j++)
			printf("\t%f", matrix->data[i * matrix->cols + j]);
		printf("\n");
	}
}

void tensorRequiresGrad (Tensor *tensor) {
	if (!tensor) {
		tensorErrorRaise();
		return;
	}
	if (tensor->grad) return;

	size_t gradSize = (size_t)tensor->rows * tensor->cols * sizeof(float);
	tensor->grad = motherMatrixBorrow(gradSize);
	if (tensor->grad) memset(tensor->grad, 0, gradSize);
}