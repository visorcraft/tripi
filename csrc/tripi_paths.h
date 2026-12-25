#ifndef TRIPI_PATHS_H
#define TRIPI_PATHS_H

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef TRIPI_INSTALL_LIBDIR
#define TRIPI_INSTALL_LIBDIR "/usr/local/lib"
#endif

#ifndef TRIPI_INSTALL_DATADIR
#define TRIPI_INSTALL_DATADIR "/usr/local/share/tripi"
#endif

static inline int tripi_path_exists(const char *path) {
    struct stat st;
    return (path && path[0] && stat(path, &st) == 0) ? 1 : 0;
}

static inline int tripi_copy_str(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0 || !src) return -1;
    size_t len = strlen(src);
    if (len >= cap) {
        dst[0] = '\0';
        return -1;
    }
    memcpy(dst, src, len + 1);
    return 0;
}

static inline int tripi_join_path(char *dst, size_t cap, const char *a, const char *b) {
    if (!dst || cap == 0 || !a || !b) return -1;
    size_t la = strlen(a), lb = strlen(b);
    if (la + 1 + lb >= cap) {
        dst[0] = '\0';
        return -1;
    }
    memcpy(dst, a, la);
    dst[la] = '/';
    memcpy(dst + la + 1, b, lb + 1);
    return 0;
}

static inline int tripi_exe_dir(char *out, size_t cap) {
    if (!out || cap < 2) return -1;
    char buf[1024];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    /* Reject exact-fill reads so silently truncated executable paths never pass. */
    if (n <= 0 || (size_t)n >= sizeof(buf) - 1) return -1;
    buf[n] = '\0';
    char *slash = strrchr(buf, '/');
    if (!slash) return -1;
    if (slash == buf) {
        return tripi_copy_str(out, cap, "/");
    }
    *slash = '\0';
    return tripi_copy_str(out, cap, buf);
}

static inline int tripi_dir_has_file(const char *dir, const char *name) {
    if (!dir || !dir[0] || !name || !name[0]) return 0;
    char p[1280];
    if (tripi_join_path(p, sizeof(p), dir, name) != 0) return 0;
    return tripi_path_exists(p);
}

static inline const char *tripi_resolve_spv_dir(const char *override_dir, char *buf, size_t cap) {
    if (!buf || cap == 0) return NULL;
    buf[0] = '\0';
    if (override_dir && override_dir[0]) {
        return (tripi_copy_str(buf, cap, override_dir) == 0) ? buf : NULL;
    }
    const char *env = getenv("TRIPI_SPV_DIR");
    if (env && env[0]) {
        return (tripi_copy_str(buf, cap, env) == 0) ? buf : NULL;
    }
    char exe[1024];
    if (tripi_exe_dir(exe, sizeof(exe)) == 0) {
        if (tripi_dir_has_file(exe, "valhall_head_reduce.spv") ||
            tripi_dir_has_file(exe, "valhall_vis_bf16.spv")) {
            return (tripi_copy_str(buf, cap, exe) == 0) ? buf : NULL;
        }
        char cand[1280];
        if (tripi_join_path(cand, sizeof(cand), exe, "../share/tripi/shaders") == 0 &&
            (tripi_dir_has_file(cand, "valhall_head_reduce.spv") ||
             tripi_dir_has_file(cand, "valhall_vis_bf16.spv"))) {
            return (tripi_copy_str(buf, cap, cand) == 0) ? buf : NULL;
        }
        if (tripi_join_path(cand, sizeof(cand), exe, "../build") == 0 &&
            (tripi_dir_has_file(cand, "valhall_head_reduce.spv") ||
             tripi_dir_has_file(cand, "valhall_vis_bf16.spv"))) {
            return (tripi_copy_str(buf, cap, cand) == 0) ? buf : NULL;
        }
    }
    if (tripi_dir_has_file(TRIPI_INSTALL_DATADIR "/shaders", "valhall_head_reduce.spv") ||
        tripi_dir_has_file(TRIPI_INSTALL_DATADIR "/shaders", "valhall_vis_bf16.spv")) {
        return (tripi_copy_str(buf, cap, TRIPI_INSTALL_DATADIR "/shaders") == 0) ? buf : NULL;
    }
    return NULL;
}

static inline const char *tripi_resolve_lib_dir(const char *override_dir, char *buf, size_t cap) {
    if (!buf || cap == 0) return NULL;
    buf[0] = '\0';
    if (override_dir && override_dir[0]) {
        return (tripi_copy_str(buf, cap, override_dir) == 0) ? buf : NULL;
    }
    const char *env = getenv("TRIPI_LIB_DIR");
    if (env && env[0]) {
        return (tripi_copy_str(buf, cap, env) == 0) ? buf : NULL;
    }
    char exe[1024];
    if (tripi_exe_dir(exe, sizeof(exe)) == 0) {
        if (tripi_dir_has_file(exe, "libtripi_cix.so.1") ||
            tripi_dir_has_file(exe, "libtripi_cix.so") ||
            tripi_dir_has_file(exe, "libtripi_v4.so.1") ||
            tripi_dir_has_file(exe, "libtripi_v4.so")) {
            return (tripi_copy_str(buf, cap, exe) == 0) ? buf : NULL;
        }
        char cand[1280];
        if (tripi_join_path(cand, sizeof(cand), exe, "../lib") == 0 &&
            (tripi_dir_has_file(cand, "libtripi_cix.so.1") ||
             tripi_dir_has_file(cand, "libtripi_cix.so") ||
             tripi_dir_has_file(cand, "libtripi_v4.so.1") ||
             tripi_dir_has_file(cand, "libtripi_v4.so"))) {
            return (tripi_copy_str(buf, cap, cand) == 0) ? buf : NULL;
        }
        if (tripi_join_path(cand, sizeof(cand), exe, "../build") == 0 &&
            (tripi_dir_has_file(cand, "libtripi_cix.so.1") ||
             tripi_dir_has_file(cand, "libtripi_cix.so"))) {
            return (tripi_copy_str(buf, cap, cand) == 0) ? buf : NULL;
        }
    }
    if (tripi_dir_has_file(TRIPI_INSTALL_LIBDIR, "libtripi_cix.so.1") ||
        tripi_dir_has_file(TRIPI_INSTALL_LIBDIR, "libtripi_cix.so") ||
        tripi_dir_has_file(TRIPI_INSTALL_LIBDIR, "libtripi_v4.so.1")) {
        return (tripi_copy_str(buf, cap, TRIPI_INSTALL_LIBDIR) == 0) ? buf : NULL;
    }
    return NULL;
}

static inline void *tripi_dlopen_lib(const char *dir_opt, const char *base_so, int flags) {
    if (!base_so || !base_so[0]) return NULL;
    char dir[1024];
    char so1[256];
    char full[1280];
    void *dl = NULL;
    int n_so1 = snprintf(so1, sizeof(so1), "%s.1", base_so);
    int has_so1 = (n_so1 > 0 && (size_t)n_so1 < sizeof(so1));
    if (dir_opt && dir_opt[0]) {
        if (has_so1 && tripi_join_path(full, sizeof(full), dir_opt, so1) == 0) {
            dl = dlopen(full, flags);
            if (dl) return dl;
        }
        if (tripi_join_path(full, sizeof(full), dir_opt, base_so) == 0) {
            dl = dlopen(full, flags);
            if (dl) return dl;
        }
        return NULL;
    }
    if (tripi_resolve_lib_dir(NULL, dir, sizeof(dir)) != NULL) {
        if (has_so1 && tripi_join_path(full, sizeof(full), dir, so1) == 0) {
            dl = dlopen(full, flags);
            if (dl) return dl;
        }
        if (tripi_join_path(full, sizeof(full), dir, base_so) == 0) {
            dl = dlopen(full, flags);
            if (dl) return dl;
        }
    }
    if (has_so1) {
        dl = dlopen(so1, flags);
        if (dl) return dl;
    }
    return dlopen(base_so, flags);
}

static inline const char *tripi_resolve_spv_file(const char *override_dir, const char *filename, char *buf, size_t cap) {
    if (!filename || !filename[0] || !buf || cap == 0) return NULL;
    char dir[1024];
    const char *sd = tripi_resolve_spv_dir(override_dir, dir, sizeof(dir));
    if (!sd) {
        buf[0] = '\0';
        return NULL;
    }
    return (tripi_join_path(buf, cap, sd, filename) == 0) ? buf : NULL;
}

#endif /* TRIPI_PATHS_H */
