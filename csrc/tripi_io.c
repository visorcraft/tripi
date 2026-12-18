/*
 * tripi_io.c - Private checked file I/O and atomic file publication helpers.
 */
#define _GNU_SOURCE

#include "tripi_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

#define TRIPI_IO_CHUNK_MAX (64u << 20)

int tripi_io_write_all_fd(int fd, const void *buf, size_t n) {
    if (n == 0) return 0;
    if (!buf) {
        errno = EINVAL;
        return -1;
    }
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        size_t chunk = (n - done > TRIPI_IO_CHUNK_MAX) ? TRIPI_IO_CHUNK_MAX : (n - done);
        ssize_t w = write(fd, p + done, chunk);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

int tripi_io_pread_all_fd(int fd, void *dst, uint64_t n, uint64_t off) {
    if (n == 0) return 0;
    if (!dst) {
        errno = EINVAL;
        return -1;
    }
    uint8_t *p = (uint8_t *)dst;
    uint64_t got = 0;
    while (got < n) {
        size_t chunk = (n - got > TRIPI_IO_CHUNK_MAX) ? TRIPI_IO_CHUNK_MAX : (size_t)(n - got);
        ssize_t r = pread(fd, p + got, chunk, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            errno = EIO;
            return -1;
        }
        got += (uint64_t)r;
    }
    return 0;
}

int tripi_io_pwrite_all_fd(int fd, const void *src, uint64_t n, uint64_t off) {
    if (n == 0) return 0;
    if (!src) {
        errno = EINVAL;
        return -1;
    }
    const uint8_t *p = (const uint8_t *)src;
    uint64_t sent = 0;
    while (sent < n) {
        size_t chunk = (n - sent > TRIPI_IO_CHUNK_MAX) ? TRIPI_IO_CHUNK_MAX : (size_t)(n - sent);
        ssize_t w = pwrite(fd, p + sent, chunk, (off_t)(off + sent));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        sent += (uint64_t)w;
    }
    return 0;
}

int tripi_io_write_file_atomic_ex(const char *path, const void *buf, size_t nbytes,
                                  mode_t mode, bool do_fsync) {
    if (!path || !path[0] || (nbytes > 0 && !buf)) {
        errno = EINVAL;
        return -1;
    }
    char tmp[4096];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (n < 0 || (size_t)n >= sizeof(tmp)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    int fd = open(tmp, O_CREAT | O_TRUNC | O_WRONLY, mode);
    if (fd < 0) return -1;

    if (nbytes > 0 && tripi_io_write_all_fd(fd, buf, nbytes) != 0) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp);
        errno = saved;
        return -1;
    }
    if (do_fsync && fsync(fd) != 0) {
        int saved = errno;
        (void)close(fd);
        (void)unlink(tmp);
        errno = saved;
        return -1;
    }
    if (close(fd) != 0) {
        int saved = errno;
        (void)unlink(tmp);
        errno = saved;
        return -1;
    }
    if (rename(tmp, path) != 0) {
        int saved = errno;
        (void)unlink(tmp);
        errno = saved;
        return -1;
    }
    return 0;
}

int tripi_io_write_file_atomic(const char *path, const void *buf, size_t nbytes) {
    return tripi_io_write_file_atomic_ex(path, buf, nbytes, 0666, false);
}
