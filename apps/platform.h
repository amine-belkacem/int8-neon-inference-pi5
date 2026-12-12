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
#include <string.h>
#include <time.h>

static inline uint64_t tq_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

/*
 * Peak resident set size of this process in kB: VmHWM from /proc/self/status,
 * the same counter the Python side reads. Not getrusage(): on Linux ru_maxrss
 * survives exec(), so a benchmark started from Python would report the peak of
 * the Python parent (about 80 MB with the test tiles loaded), not its own.
 */
static inline long tq_peak_rss_kb(void)
{
    char line[128];
    long kb = -1;
    FILE *f = fopen("/proc/self/status", "r");
    if (f == NULL) {
        return -1;
    }
    while (fgets(line, sizeof line, f) != NULL) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            if (sscanf(line + 6, "%ld", &kb) != 1) {
                kb = -1;
            }
            break;
        }
    }
    fclose(f);
    return kb;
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
