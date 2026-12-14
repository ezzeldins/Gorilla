#include <stdio.h>
#include "tensor.h"
#include "motherMatrix.h"
#include "threadPool.h"
#include "../tests/tests.h"

int main(void) {
    if (!motherMatrixCreate((size_t)64 << 20)) return 1; // 64 MB, the tests need much less

    tensorTest();
    attentionTest();
    encoderTest();
    backwardTest();
    failureTest();

    // every test gave back all its memory
    CHECK(motherMatrixLive() == 0); 

    motherMatrixReport();
    threadPoolFree();
    motherMatrixFree();

    printf("%d checks, %d failed\n", checksRun, checksFailed);
    return checksFailed ? 1 : 0;
}
