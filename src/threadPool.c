#include <stdlib.h>
#include <pthread.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <pthread/qos.h>
#endif
#include "threadPool.h"

/*
    a few threads made once. each job is split in equal parts, one part per thread.
    the caller thread does part 0, so 4 threads = caller + 3 workers.
*/

#define MAX_THREADS 16

static pthread_t threads[MAX_THREADS];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t wake = PTHREAD_COND_INITIALIZER, done = PTHREAD_COND_INITIALIZER;

static int count = 0, ready = 0, stopping = 0, pending = 0;
static unsigned long generation = 0;

static ThreadJob currentJob;
static void *currentContext;
static int currentTotal;

static void runPart (int part) {
    int start = (int)((long)currentTotal * part / count), end = (int)((long)currentTotal * (part + 1) / count);
    if (start < end) currentJob(currentContext, start, end);
}

static void *worker (void *argument) {
    int part = (int)(long)argument;
    unsigned long seen = 0;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); // ask macOS for the fast cores
#endif

    pthread_mutex_lock(&lock);
    for (;;) {
        while (generation == seen && !stopping) pthread_cond_wait(&wake, &lock);
        if (stopping) break;
        seen = generation;
        pthread_mutex_unlock(&lock);

        runPart(part);

        pthread_mutex_lock(&lock);
        if (--pending == 0) pthread_cond_signal(&done);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}

static int defaultWorkers (void) {
    const char *fromEnv = getenv("GORILLA_THREADS");
    if (fromEnv && atoi(fromEnv) > 0) return atoi(fromEnv);
#ifdef __APPLE__
    int fast = 0;
    size_t size = sizeof(fast);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &fast, &size, NULL, 0) == 0 && fast > 0) return fast;
#endif
    return 1;
}

int threadPoolCreate (int workers) {
    if (ready) return 1;
    if (workers <= 0) workers = defaultWorkers();
    if (workers > MAX_THREADS) workers = MAX_THREADS;

    count = 1;
    stopping = 0;
    for (int i = 1; i < workers; i++) {
        if (pthread_create(&threads[i], NULL, worker, (void *)(long)i) != 0) break;
        count++;
    }
    ready = 1;
    return 1;
}

void threadPoolFree (void) {
    if (!ready) return;
    pthread_mutex_lock(&lock);
    stopping = 1;
    pthread_cond_broadcast(&wake);
    pthread_mutex_unlock(&lock);

    for (int i = 1; i < count; i++) pthread_join(threads[i], NULL);
    count = 0;
    ready = 0;
}

int threadPoolWorkers (void) {
    if (!ready) threadPoolCreate(0);
    return count;
}

void threadPoolRun (ThreadJob job, void *context, int total) {
    if (!ready) threadPoolCreate(0);
    if (count == 1 || total < 2) {
        if (total > 0) job(context, 0, total);
        return;
    }

    pthread_mutex_lock(&lock);
    currentJob = job;
    currentContext = context;
    currentTotal = total;
    pending = count - 1;
    generation++;
    pthread_cond_broadcast(&wake);
    pthread_mutex_unlock(&lock);

    runPart(0);

    pthread_mutex_lock(&lock);
    while (pending > 0) pthread_cond_wait(&done, &lock);
    pthread_mutex_unlock(&lock);
}
