/*
 * tripi_io.h - Private checked file I/O and atomic file publication helpers.
 */
#ifndef TRIPI_IO_H
#define TRIPI_IO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Write exactly n bytes to fd, retrying on EINTR and short writes.
 * Returns 0 on success, -1 on error (with errno set). */
int tripi_io_write_all_fd(int fd, const void *buf, size_t n);

/* Positional read/write of exactly n bytes at offset off, retrying on EINTR
 * and short transfers. Returns 0 on success, -1 on error or premature EOF. */
int tripi_io_pread_all_fd(int fd, void *dst, uint64_t n, uint64_t off);
int tripi_io_pwrite_all_fd(int fd, const void *src, uint64_t n, uint64_t off);

/* Atomically write buf[0..nbytes) to path via a sibling ".tmp" file and rename.
 * Preserves errno across cleanup and unlinks the temporary file on any failure.
 * Never removes an existing file at path on failure. */
int tripi_io_write_file_atomic_ex(const char *path, const void *buf, size_t nbytes,
                                  mode_t mode, bool do_fsync);

/* Default mode (0666 & ~umask, matching fopen("wb")), without fsync. */
int tripi_io_write_file_atomic(const char *path, const void *buf, size_t nbytes);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_IO_H */
