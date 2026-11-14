#ifndef TQ_CHECK_H
#define TQ_CHECK_H

/*
 * Minimal self-checking test helpers. Each check prints
 *   ECHEC <name>: obtenu=<got> attendu=<expected>
 * on failure and the test executable returns 1 if any check failed, which is
 * what ctest looks at. No framework: the engine has no dependencies and I want
 * the tests to build with the same bare cross-compiler.
 */

#include <inttypes.h>
#include <stdio.h>

static int tq_check_failures = 0;
static int tq_check_count = 0;

#define TQ_CHECK_EQ_U32(name, got, expected)                                              \
    do {                                                                                  \
        const uint32_t tq_got_ = (uint32_t)(got);                                         \
        const uint32_t tq_exp_ = (uint32_t)(expected);                                    \
        ++tq_check_count;                                                                 \
        if (tq_got_ != tq_exp_) {                                                         \
            ++tq_check_failures;                                                          \
            printf("ECHEC %s: obtenu=0x%08" PRIX32 " attendu=0x%08" PRIX32 "\n", (name),  \
                   tq_got_, tq_exp_);                                                     \
        }                                                                                 \
    } while (0)

#define TQ_CHECK_EQ_INT(name, got, expected)                                              \
    do {                                                                                  \
        const long long tq_got_ = (long long)(got);                                       \
        const long long tq_exp_ = (long long)(expected);                                  \
        ++tq_check_count;                                                                 \
        if (tq_got_ != tq_exp_) {                                                         \
            ++tq_check_failures;                                                          \
            printf("ECHEC %s: obtenu=%lld attendu=%lld\n", (name), tq_got_, tq_exp_);     \
        }                                                                                 \
    } while (0)

static inline int tq_check_report(const char *suite)
{
    printf("%s: %d/%d checks passed\n", suite, tq_check_count - tq_check_failures,
           tq_check_count);
    return tq_check_failures == 0 ? 0 : 1;
}

#endif /* TQ_CHECK_H */
