/*
 * tripi_time.h - Private monotonic clock helper.
 */
#ifndef TRIPI_TIME_H
#define TRIPI_TIME_H

#include <time.h>

static inline double tripi_mono_sec(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#endif /* TRIPI_TIME_H */
