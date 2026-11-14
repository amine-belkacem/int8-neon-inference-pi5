#ifndef TQ_APPS_PLATFORM_H
#define TQ_APPS_PLATFORM_H

/*
 * The few OS-specific bits the benchmark needs: a monotonic clock, the peak
 * resident memory, and the Pi's temperature and CPU clock from sysfs. On the
 * Pi (Linux) everything is real; on Windows the clock works (for local smoke
 * tests) and the rest reads as -1, which the scripts treat as "not measured".
 */

#include <stdint.h>
#include <stdio.h>

#if defined(_WIN32)
#include <windows.h>

static inline uint64_t tq_now_ns(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&t);
    return (uint64_t)((double)t.QuadPart * 1e9 / (double)freq.QuadPart);
}

static inline long tq_peak_rss_kb(void)
{
    return -1;
}
#else
#include <sys/resource.h>
#include <time.h>

static inline uint64_t tq_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

/* Peak resident set size of this process in kB (Linux reports ru_maxrss in kB). */
static inline long tq_peak_rss_kb(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return -1;
    }
    return ru.ru_maxrss;
}
#endif

/* First integer of a sysfs file, or -1. */
static inline long tq_read_sysfs_long(const char *path)
{
    long v = -1;
    FILE *f = fopen(path, "r");
    if (f != NULL) {
        if (fscanf(f, "%ld", &v) != 1) {
            v = -1;
        }
        fclose(f);
    }
    return v;
}

#define TQ_SYSFS_TEMP "/sys/class/thermal/thermal_zone0/temp"
#define TQ_SYSFS_FREQ "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"

#endif /* TQ_APPS_PLATFORM_H */
