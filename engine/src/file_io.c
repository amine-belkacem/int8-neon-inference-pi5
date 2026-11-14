/*
 * Load-time helpers. This is the only file of the engine that allocates, and
 * it is only used before inference starts (tests/c/check_no_alloc.cmake checks
 * that the inference objects never reference the allocator).
 */

#include <stdio.h>
#include <stdlib.h>

#include "tq/tinyq.h"

void *tq_alloc_aligned(size_t size)
{
    /* aligned_alloc wants a size that is a multiple of the alignment (C11). */
    const size_t padded = (size + TQ_ALIGN - 1) / TQ_ALIGN * TQ_ALIGN + TQ_ALIGN;
#if defined(_WIN32)
    return _aligned_malloc(padded, TQ_ALIGN);
#else
    return aligned_alloc(TQ_ALIGN, padded);
#endif
}

void tq_free_aligned(void *p)
{
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

tq_status tq_read_file(const char *path, uint8_t **data, size_t *size)
{
    if (path == NULL || data == NULL || size == NULL) {
        return TQ_ERR_ARG;
    }
    *data = NULL;
    *size = 0;

    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return TQ_ERR_IO;
    }
    tq_status st = TQ_ERR_IO;
    uint8_t *buf = NULL;
    long len = -1;
    if (fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0) {
        const size_t n = (size_t)len;
        buf = (uint8_t *)tq_alloc_aligned(n);
        if (buf != NULL && fread(buf, 1, n, f) == n) {
            *data = buf;
            *size = n;
            st = TQ_OK;
        }
    }
    fclose(f);
    if (st != TQ_OK) {
        tq_free_aligned(buf);
    }
    return st;
}
