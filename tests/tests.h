#pragma once
#include <math.h>
#include "tensor.h"
#include "attention.h"
#include "encoder.h"

/*
    every check counts, a failed one prints where it is.
    main returns 1 if any check failed, so CI goes red.
*/
extern int checksRun, checksFailed;
void checkResult (int ok, const char *file, int line, const char *what);

#define CHECK(condition) checkResult(!!(condition), __FILE__, __LINE__, #condition)
#define CHECK_NEAR(value, expected, tolerance) \
    checkResult(fabs((double)(value) - (double)(expected)) <= (tolerance), __FILE__, __LINE__, #value " ~= " #expected)

void randomDataFill (Tensor *tensor);
void randomTransformerFill (Transformer *transformer, ModelConfig *modelConfig);
float maxDifference (Tensor *a, Tensor *b);

void tensorTest (void);
void attentionTest (void);
void encoderTest (void);
void backwardTest (void);
void failureTest (void);
