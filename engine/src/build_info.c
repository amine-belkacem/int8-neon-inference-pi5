#include "tq/build_info.h"

int tq_has_neon(void)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int tq_has_dotprod(void)
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

const char *tq_build_target(void)
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return "aarch64 neon dotprod";
#elif defined(__aarch64__) && defined(__ARM_NEON)
    return "aarch64 neon";
#elif defined(__aarch64__)
    return "aarch64 scalar";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86-64 scalar";
#else
    return "unknown scalar";
#endif
}
