#pragma once
#include <stddef.h>

#define MOTHER_ALIGNMENT 64 // 1 cache line, block by block borrowing

int motherMatrixCreate (size_t capacity);
void motherMatrixFree (void);
void *motherMatrixBorrow (size_t bytes);
void motherMatrixReturn (void *memory);
size_t motherMatrixCapacity (void);
size_t motherMatrixLive (void);
size_t motherMatrixPeak (void);
long motherMatrixFailures (void); // borrows that got NULL, a training step compares it before and after

#ifdef MOTHER_MATRIX_FAULTS
void motherMatrixFailAfter (long borrows);
#endif
void motherMatrixReport (void);
