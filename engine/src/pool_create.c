/*
 * Creating and destroying the thread pool. Load time only: this allocates
 * and starts threads, which is why it is kept out of the inference objects
 * that the no_alloc test checks (like file_io.c).
 */

#include <stdlib.h>

#include "pool_internal.h"

tq_status tq_pool_create(int n_threads, tq_pool **out)
{
    if (out == NULL || n_threads < 1 || n_threads > TQ_MAX_THREADS) {
        return TQ_ERR_ARG;
    }
    *out = NULL;
    tq_pool *pool = (tq_pool *)calloc(1, sizeof *pool);
    if (pool == NULL) {
        return TQ_ERR_ARG;
    }
    pool->n_threads = n_threads;
    atomic_init(&pool->generation, 0u);
    atomic_init(&pool->pending, 0);
    atomic_init(&pool->sleepers, 0);
    atomic_init(&pool->stop, 0);
    if (pthread_mutex_init(&pool->mutex, NULL) != 0) {
        free(pool);
        return TQ_ERR_ARG;
    }
    if (pthread_cond_init(&pool->wake, NULL) != 0) {
        pthread_mutex_destroy(&pool->mutex);
        free(pool);
        return TQ_ERR_ARG;
    }
    for (int i = 0; i < n_threads - 1; ++i) {
        pool->ctx[i].pool = pool;
        pool->ctx[i].part = i + 1;
        if (pthread_create(&pool->workers[i], NULL, tq_pool_worker, &pool->ctx[i]) != 0) {
            tq_pool_destroy(pool);
            return TQ_ERR_ARG;
        }
        pool->n_started = i + 1;
    }
    *out = pool;
    return TQ_OK;
}

void tq_pool_destroy(tq_pool *pool)
{
    if (pool == NULL) {
        return;
    }
    atomic_store(&pool->stop, 1);
    atomic_fetch_add(&pool->generation, 1u);
    pthread_mutex_lock(&pool->mutex);
    pthread_cond_broadcast(&pool->wake);
    pthread_mutex_unlock(&pool->mutex);
    for (int i = 0; i < pool->n_started; ++i) {
        pthread_join(pool->workers[i], NULL);
    }
    pthread_cond_destroy(&pool->wake);
    pthread_mutex_destroy(&pool->mutex);
    free(pool);
}
