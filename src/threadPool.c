#include <stdlib.h>
#include <pthread.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <pthread/qos.h>
#endif
#include "threadPool.h"

/*
    we make the threads one time.
    a job is cut in equal parts, one part for each thread.
    the main thread does part 0 too, so 4 threads = main + 3 more.
*/

#define MAX_THREADS 16

static pthread_t threads[MAX_THREADS];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t wake = PTHREAD_COND_INITIALIZER, done = PTHREAD_COND_INITIALIZER;

static int count = 0, ready = 0, stopping = 0, pending = 0, busy = 0;
static unsigned long generation = 0, firstGeneration = 0;

static ThreadJob currentJob;
static void *currentContext;
static int currentTotal;

static void runPart (int part) {
    int start = (int)((long)currentTotal * part / count), end = (int)((long)currentTotal * (part + 1) / count);
    if (start < end) currentJob(currentContext, start, end);
}

static void *worker (void *argument) {
    int part = (int)(long)argument;
    unsigned long seen = firstGeneration; // old jobs are not ours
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
    firstGeneration = generation;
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

void threadPoolRun (ThreadJob job, void *context, int total) {
    if (!ready) threadPoolCreate(0);
    pthread_mutex_lock(&lock);
    int inside = busy; // a job inside a job: this thread does all of it
    if (!inside && count > 1 && total > 1) busy = 1;
    pthread_mutex_unlock(&lock);

    if (inside || count == 1 || total < 2) {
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
    busy = 0;
    pthread_mutex_unlock(&lock);
}
