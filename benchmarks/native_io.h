/* Shared syscall I/O for fused C baselines.
 *
 * Matches Rattle `std::fs::read` / `std::fs::write`: open + fstat + one read,
 * then one write of a packed buffer. No fopen/fseek/ftell/fread/fwrite.
 *
 * RSO1 is allocated once (`13 + valid_len + nrows * 4`). The kernel writes
 * the header, validity bits, and values in place. There is no second malloc
 * and no memcpy of the 4.1 MB value array.
 */
#ifndef RATTLE_SPARK_NATIVE_IO_H
#define RATTLE_SPARK_NATIVE_IO_H

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double ns_seconds(struct timespec a, struct timespec b) {
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
}

static uint8_t *read_all(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        close(fd);
        return NULL;
    }
    size_t n = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) {
        close(fd);
        return NULL;
    }
    ssize_t got = read(fd, buf, n);
    close(fd);
    if (got != (ssize_t)n) {
        free(buf);
        return NULL;
    }
    *out_len = n;
    return buf;
}

static int write_all(const char *path, const uint8_t *buf, size_t n) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return -1;
    }
    ssize_t put = write(fd, buf, n);
    close(fd);
    return put == (ssize_t)n ? 0 : -1;
}

static int write_overflow(const char *path) {
    uint8_t buf[12];
    memcpy(buf, "RSO1", 4);
    uint32_t status = 1;
    uint32_t zero = 0;
    memcpy(buf + 4, &status, 4);
    memcpy(buf + 8, &zero, 4);
    return write_all(path, buf, 12);
}

static int parse_rsk1_i32x2(
    const uint8_t *bytes,
    size_t size,
    uint32_t *nrows_out,
    const uint8_t **valid0,
    const uint8_t **valid1,
    const int32_t **vals0,
    const int32_t **vals1
) {
    if (size < 12 || memcmp(bytes, "RSK1", 4) != 0) {
        return 4;
    }
    uint32_t nrows, ncols;
    memcpy(&nrows, bytes + 4, 4);
    memcpy(&ncols, bytes + 8, 4);
    if (ncols != 2) {
        return 4;
    }
    size_t at = 12;
    size_t valid_len = ((size_t)nrows + 7) / 8;
    const uint8_t *valid[2] = {NULL, NULL};
    const int32_t *vals[2] = {NULL, NULL};
    for (int col = 0; col < 2; col++) {
        if (at + 1 + valid_len + (size_t)nrows * 4 > size || bytes[at] != 1) {
            return 4;
        }
        at += 1;
        valid[col] = bytes + at;
        at += valid_len;
        vals[col] = (const int32_t *)(bytes + at);
        at += (size_t)nrows * 4;
    }
    *nrows_out = nrows;
    *valid0 = valid[0];
    *valid1 = valid[1];
    *vals0 = vals[0];
    *vals1 = vals[1];
    return 0;
}

/* One packed RSO1 buffer. `*out_valid` / `*out_vals` alias the payload. */
static uint8_t *alloc_rso1_i32(
    uint32_t nrows,
    size_t *out_len,
    uint8_t **out_valid,
    int32_t **out_vals
) {
    size_t valid_len = ((size_t)nrows + 7) / 8;
    size_t n = 13 + valid_len + (size_t)nrows * 4;
    uint8_t *buf = (uint8_t *)calloc(1, n);
    if (!buf) {
        return NULL;
    }
    memcpy(buf, "RSO1", 4);
    uint32_t status = 0;
    memcpy(buf + 4, &status, 4);
    memcpy(buf + 8, &nrows, 4);
    buf[12] = 1;
    *out_valid = buf + 13;
    *out_vals = (int32_t *)(buf + 13 + valid_len);
    *out_len = n;
    return buf;
}

static int bit_set(const uint8_t *bits, uint32_t index) {
    return (bits[index / 8] >> (index % 8)) & 1;
}

static void set_bit(uint8_t *bits, uint32_t index) {
    bits[index / 8] |= (uint8_t)(1u << (index % 8));
}

#endif
