#pragma once
#include <stddef.h>

#define MOTHER_ALIGNMENT 64 // 1 cache line (block by block borrowing)

int motherMatrixCreate (size_t capacity);
void motherMatrixFree (void);
void *motherMatrixBorrow (size_t bytes);
void motherMatrixReturn (void *memory);
size_t motherMatrixCapacity (void);
size_t motherMatrixLive (void);
size_t motherMatrixPeak (void);
void motherMatrixReport (void);
long motherMatrixFailures (void);

void motherMatrixFailAfter (long borrows);
int motherMatrixFailPending (void);
