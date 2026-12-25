#pragma once
#include <math.h>
#include "tensor.h"
#include "attention.h"
#include "encoder.h"

extern int checksRun, checksFailed;
void checkResult (int ok, const char *file, int line, const char *what);

#define CHECK(condition) checkResult(!!(condition), __FILE__, __LINE__, #condition)
#define CHECK_NEAR(value, expected, tolerance) CHECK(fabs((double)(value) - (double)(expected)) <= (tolerance))

extern ModelConfig modelConfig;
extern ModelConfig smallConfig; // small enough for finite differences and failure sweeps

void randomFill (Tensor *tensor, float range);
void randomModel (Transformer *transformer, ModelConfig *modelConfig, float range);
float worse (float worst, float difference); // NAN sticks -> so it fails every check
float maxDifference (Tensor *a, Tensor *b);

void tensorTest (void);
void attentionTest (void);
void encoderTest (void);
void backwardTest (void);
void failureTest (void);
