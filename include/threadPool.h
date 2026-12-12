#pragma once

#define SMALL_WORK 65536 // less work than this: one thread is faster
#define SMALL_HEADS 4096 // seqLen * seqLen less than this: heads run on one thread

typedef void (*ThreadJob) (void *context, int start, int end);

int threadPoolCreate (int workers);
void threadPoolFree (void);
void threadPoolRun (ThreadJob job, void *context, int total);
