/*
 * The inference side of the thread pool: hand out a job, run part 0, wait.
 * No allocation here (checked by the no_alloc test); creation is in
 * pool_create.c. The synchronisation protocol is described in pool_internal.h.
 */

#include "pool_internal.h"

int tq_pool_threads(const tq_pool *pool)
{
    return pool == NULL ? 1 : pool->n_threads;
}

void tq_pool_run(tq_pool *pool, tq_task_fn fn, void *arg)
{
    if (pool == NULL || pool->n_threads == 1) {
        fn(arg, 0, 1);
        return;
    }
    pool->fn = fn;
    pool->arg = arg;
    atomic_store_explicit(&pool->pending, pool->n_threads - 1, memory_order_relaxed);
    atomic_fetch_add(&pool->generation, 1u); /* seq_cst: publishes fn, arg, pending */
    if (atomic_load(&pool->sleepers) > 0) {
        pthread_mutex_lock(&pool->mutex);
        pthread_cond_broadcast(&pool->wake);
        pthread_mutex_unlock(&pool->mutex);
    }
    fn(arg, 0, pool->n_threads);
    while (atomic_load_explicit(&pool->pending, memory_order_acquire) != 0) {
        tq_cpu_relax();
    }
}

void *tq_pool_worker(void *vctx)
{
    tq_worker_ctx *ctx = (tq_worker_ctx *)vctx;
    tq_pool *pool = ctx->pool;
    /* The generation starts at 0 and only tq_pool_run / tq_pool_destroy change
     * it. Starting from 0 rather than reading it means a job handed out
     * before this thread got here is still seen as new, not skipped (which
     * would leave the caller waiting forever). */
    unsigned seen = 0;

    for (;;) {
        unsigned gen;
        int spins = 0;
        while ((gen = atomic_load_explicit(&pool->generation, memory_order_acquire)) == seen) {
            if (++spins < TQ_POOL_SPIN_LIMIT) {
                tq_cpu_relax();
                continue;
            }
            pthread_mutex_lock(&pool->mutex);
            atomic_fetch_add(&pool->sleepers, 1);
            while (atomic_load(&pool->generation) == seen) {
                pthread_cond_wait(&pool->wake, &pool->mutex);
            }
            atomic_fetch_sub(&pool->sleepers, 1);
            pthread_mutex_unlock(&pool->mutex);
            spins = 0;
        }
        seen = gen;
        if (atomic_load(&pool->stop)) {
            return NULL;
        }
        pool->fn(pool->arg, ctx->part, pool->n_threads);
        atomic_fetch_sub_explicit(&pool->pending, 1, memory_order_release);
    }
}
