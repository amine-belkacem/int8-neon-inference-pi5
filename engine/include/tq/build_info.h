#ifndef TQ_BUILD_INFO_H
#define TQ_BUILD_INFO_H

/*
 * What the compiler was allowed to use for this build. Benchmarks print these
 * next to every result, so a number can never be attributed to NEON code that
 * was not actually compiled in.
 */

/* 1 if compiled for AArch64 with Advanced SIMD (NEON), 0 otherwise. */
int tq_has_neon(void);

/* 1 if the dot-product extension (SDOT/UDOT, Armv8.2-A) is enabled, 0 otherwise. */
int tq_has_dotprod(void);

/* Short human-readable description, e.g. "aarch64 neon dotprod". */
const char *tq_build_target(void);

#endif /* TQ_BUILD_INFO_H */
