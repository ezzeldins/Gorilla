#pragma once

typedef void (*ThreadJob) (void *context, int start, int end);

int threadPoolCreate (int workers);
void threadPoolFree (void);
int threadPoolWorkers (void);
void threadPoolRun (ThreadJob job, void *context, int total);
