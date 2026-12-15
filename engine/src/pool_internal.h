#ifndef TQ_POOL_INTERNAL_H
#define TQ_POOL_INTERNAL_H

/*
 * Thread pool shared by pool.c (the inference path: hand out one job, wait
 * for it, no allocation, checked by the no_alloc test) and pool_create.c
 * (creation and destruction, which allocate and start threads, load time
 * only).
 *
 * One job = fn(arg, part, n_parts) for part = 0 .. n_parts - 1. The calling
 * thread runs part 0, worker i runs part i. Handing out a job:
 *   - fn and arg are written, then `generation` is incremented with release
 *     order; a worker that sees the new generation (acquire) sees fn and arg.
 *   - Workers spin on `generation` for SPIN_LIMIT rounds, then sleep on the
 *     condition variable. A sleeping worker is counted in `sleepers`, which
 *     it increments under the mutex before checking `generation` one last
 *     time; the caller increments `generation` before reading `sleepers`.
 *     Both are sequentially consistent, so either the caller sees the
 *     sleeper and broadcasts (under the mutex, so the wake-up cannot be
 *     lost), or the worker sees the new generation and does not sleep.
 *   - Each worker decrements `pending` (release) when its part is done; the
 *     caller spins until it reaches 0 (acquire), so every output written by
 *     a worker is visible to the next op.
 */

#include <pthread.h>
#include <stdatomic.h>

#include "tq/tinyq.h"

typedef void (*tq_task_fn)(void *arg, int part, int n_parts);

typedef struct {
    struct tq_pool *pool;
    int part;
} tq_worker_ctx;

struct tq_pool {
    int n_threads; /* workers + the calling thread */
    pthread_t workers[TQ_MAX_THREADS - 1];
    tq_worker_ctx ctx[TQ_MAX_THREADS - 1];
    int n_started;
    pthread_mutex_t mutex;
    pthread_cond_t wake;
    atomic_uint generation;
    atomic_int pending;
    atomic_int sleepers;
    atomic_int stop;
    tq_task_fn fn;
    void *arg;
};

/* Spin rounds before a worker sleeps: long enough to bridge the gap between
 * two ops of one inference, short enough not to burn a core when idle. */
#define TQ_POOL_SPIN_LIMIT 200000

static inline void tq_cpu_relax(void)
{
#if defined(__aarch64__)
    __asm__ volatile("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause");
#endif
}

/* Runs fn on every part, part 0 on the calling thread; returns when all are done. */
void tq_pool_run(tq_pool *pool, tq_task_fn fn, void *arg);

/* Worker main loop (argument: its tq_worker_ctx), in pool.c so that what a
 * worker does per job is in the objects the no_alloc test checks. */
void *tq_pool_worker(void *ctx);

#endif /* TQ_POOL_INTERNAL_H */
