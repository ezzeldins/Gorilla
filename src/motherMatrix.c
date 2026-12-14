#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include "motherMatrix.h"

/*
    one big memory block for the whole program.
    we take memory from it and give it back.

    [ block | block | free | block | ............ free ............ ]
      every block = [ header (64B) | data (64B steps) ]
*/

typedef struct Block {
    size_t size; // size with the header
    size_t previousSize; // size of the block before, 0 if first
    int isFree;
    struct Block *nextFree;
    struct Block *previousFree;
} Block;

typedef struct {
    void *raw; // pointer from malloc, we free this one
    char *base;
    size_t capacity;
    size_t live;
    size_t peak;
    long borrows;
    long returns;
    long failures;  // borrows that got NULL, the training step uses it to know something failed
    long failAfter;
    Block *freeList;
} MotherMatrix;

static MotherMatrix mother;

#define HEADER_SIZE (((sizeof(Block) + MOTHER_ALIGNMENT - 1) / MOTHER_ALIGNMENT) * MOTHER_ALIGNMENT)
#define MIN_BLOCK_SIZE (HEADER_SIZE + MOTHER_ALIGNMENT)

static size_t alignUp (size_t bytes) {
    return ((bytes + MOTHER_ALIGNMENT - 1) / MOTHER_ALIGNMENT) * MOTHER_ALIGNMENT;
}

static Block *nextBlock (Block *block) {
    char *next = (char *)block + block->size;
    return next < mother.base + mother.capacity ? (Block *)next : NULL;
}

static Block *previousBlock (Block *block) {
    return block->previousSize ? (Block *)((char *)block - block->previousSize) : NULL;
}

static void freeListPush (Block *block) {
    block->isFree = 1, block->previousFree = NULL, block->nextFree = mother.freeList;
    if (mother.freeList) mother.freeList->previousFree = block;
    mother.freeList = block;
}

static void freeListUnlink (Block *block) {
    if (block->previousFree) block->previousFree->nextFree = block->nextFree;
    else mother.freeList = block->nextFree;

    if (block->nextFree) block->nextFree->previousFree = block->previousFree;
    block->isFree = 0, block->nextFree = NULL, block->previousFree = NULL;
}

int motherMatrixCreate (size_t capacity) {
    if (mother.raw) {
        printf("motherMatrix: already alive with %zu bytes, free it before creating another one\n", mother.capacity);
        return 0;
    }

    capacity = alignUp(capacity);
    if (capacity < MIN_BLOCK_SIZE) capacity = MIN_BLOCK_SIZE;

    mother.raw = malloc(capacity + MOTHER_ALIGNMENT); // the only malloc
    if (!mother.raw) {
        printf("motherMatrix: the system refused to give %zu bytes\n", capacity);
        return 0;
    }

    // C99 has no aligned_alloc, so we align by hand
    mother.base = (char *)(((uintptr_t)mother.raw + MOTHER_ALIGNMENT - 1) / MOTHER_ALIGNMENT * MOTHER_ALIGNMENT);
    mother.capacity = capacity;
    mother.live = 0, mother.peak = 0, mother.borrows = 0, mother.returns = 0;
    mother.freeList = NULL;

    Block *wholeMatrix = (Block *)mother.base;
    wholeMatrix->size = capacity, wholeMatrix->previousSize = 0;
    freeListPush(wholeMatrix);

    return 1;
}

void motherMatrixFree (void) {
    if (!mother.raw) return;

    if (mother.live)
        printf("motherMatrix: dying with %zu bytes still borrowed (%ld borrows, %ld returns)\n",
               mother.live, mother.borrows, mother.returns);

    free(mother.raw);
    memset(&mother, 0, sizeof(mother));
}

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER; // many threads can borrow at the same time

static void *borrow (size_t bytes) {
    if (!mother.base) {
        printf("motherMatrix: %zu bytes borrowed before motherMatrixCreate\n", bytes);
        mother.failures++;
        return NULL;
    }

    if (mother.failAfter > 0 && --mother.failAfter == 0) {
        mother.failures++;
        return NULL;
    }

    size_t needed = HEADER_SIZE + alignUp(bytes ? bytes : 1);

    Block *best = NULL;
    for (Block *block = mother.freeList; block; block = block->nextFree) {
        if (block->size < needed || (best && block->size >= best->size)) continue;

        best = block;
        if (best->size == needed) break;
    }

    if (!best) {
        printf("motherMatrix: out of memory, asked %zu bytes with %zu live of %zu (peak %zu)\n",
               bytes, mother.live, mother.capacity, mother.peak);
        mother.failures++;
        return NULL;
    }

    freeListUnlink(best);

    if (best->size - needed >= MIN_BLOCK_SIZE) {
        Block *rest = (Block *)((char *)best + needed);
        rest->size = best->size - needed, rest->previousSize = needed;

        Block *afterRest = nextBlock(rest);
        if (afterRest) afterRest->previousSize = rest->size;

        best->size = needed;
        freeListPush(rest);
    }

    mother.live += best->size, mother.borrows++;
    if (mother.live > mother.peak) mother.peak = mother.live;

#ifdef MOTHER_MATRIX_POISON
    // 0xFF bytes are NaN, so reading before writing is easy to see
    memset((char *)best + HEADER_SIZE, 0xFF, best->size - HEADER_SIZE);
#endif

    return (char *)best + HEADER_SIZE;
}

static void giveBack (void *memory) {
    if (!memory) return;

    Block *block = (Block *)((char *)memory - HEADER_SIZE);
    if ((char *)block < mother.base || (char *)block >= mother.base + mother.capacity || block->isFree) {
        printf("motherMatrix: %p was returned but it's not a live block of the motherMatrix\n", memory);
        return;
    }

    mother.live -= block->size, mother.returns++;

    Block *after = nextBlock(block);
    if (after && after->isFree) {
        freeListUnlink(after);
        block->size += after->size;
    }

    Block *before = previousBlock(block);
    if (before && before->isFree) {
        freeListUnlink(before);
        before->size += block->size;
        block = before;
    }

    after = nextBlock(block);
    if (after) after->previousSize = block->size;

    freeListPush(block);
}

void *motherMatrixBorrow (size_t bytes) {
    pthread_mutex_lock(&lock);
    void *memory = borrow(bytes);
    pthread_mutex_unlock(&lock);
    return memory;
}

void motherMatrixReturn (void *memory) {
    pthread_mutex_lock(&lock);
    giveBack(memory);
    pthread_mutex_unlock(&lock);
}

size_t motherMatrixCapacity (void) {
    return mother.capacity;
}

size_t motherMatrixLive (void) {
    return mother.live;
}

size_t motherMatrixPeak (void) {
    return mother.peak;
}

long motherMatrixFailures (void) {
    pthread_mutex_lock(&lock);
    long failures = mother.failures;
    pthread_mutex_unlock(&lock);
    return failures;
}

void motherMatrixFailAfter (long borrows) {
    pthread_mutex_lock(&lock);
    mother.failAfter = borrows > 0 ? borrows : 0;
    pthread_mutex_unlock(&lock);
}

int motherMatrixFailPending (void) {
    pthread_mutex_lock(&lock);
    int pending = mother.failAfter > 0;
    pthread_mutex_unlock(&lock);
    return pending;
}

void motherMatrixReport (void) {
    printf("motherMatrix: capacity %.2f MB | live %.2f MB | peak %.2f MB | %ld borrows, %ld returns\n",
           mother.capacity / 1048576.0, mother.live / 1048576.0, mother.peak / 1048576.0,
           mother.borrows, mother.returns);
}
