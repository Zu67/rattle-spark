/* Fused conventional baseline for the Milestone 1 CASE query.
 *
 * Reads the same RSK1 batch the Rattle worker reads and writes the same RSO1
 * result. Compile with: gcc -O3 -march=native -o native_case native_case.c
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int bit_set(const uint8_t *bits, uint32_t index) {
    return (bits[index / 8] >> (index % 8)) & 1;
}

static void set_bit(uint8_t *bits, uint32_t index) {
    bits[index / 8] |= (uint8_t)(1u << (index % 8));
}

static double ns_seconds(struct timespec a, struct timespec b) {
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        return 2;
    }
    int timed = argc == 4 && strcmp(argv[3], "--time") == 0;
    struct timespec t0, t1, t2, t3;
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
    }
    FILE *in = fopen(argv[1], "rb");
    if (!in) {
        return 3;
    }
    if (fseek(in, 0, SEEK_END) != 0) {
        return 3;
    }
    long size = ftell(in);
    if (size < 12) {
        return 4;
    }
    rewind(in);
    uint8_t *bytes = malloc((size_t)size);
    if (!bytes || fread(bytes, 1, (size_t)size, in) != (size_t)size) {
        return 3;
    }
    fclose(in);
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
    }
    if (memcmp(bytes, "RSK1", 4) != 0) {
        return 4;
    }
    uint32_t nrows, ncols;
    memcpy(&nrows, bytes + 4, 4);
    memcpy(&ncols, bytes + 8, 4);
    if (ncols != 2) {
        return 4;
    }
    size_t at = 12;
    size_t valid_len = (nrows + 7) / 8;
    const uint8_t *valid[2];
    const int32_t *vals[2];
    for (int col = 0; col < 2; col++) {
        if (at + 1 + valid_len + (size_t)nrows * 4 > (size_t)size || bytes[at] != 1) {
            return 4;
        }
        at += 1;
        valid[col] = bytes + at;
        at += valid_len;
        vals[col] = (const int32_t *)(bytes + at);
        at += (size_t)nrows * 4;
    }

    uint8_t *out_valid = calloc(valid_len, 1);
    int32_t *out_vals = malloc((size_t)nrows * 4);
    if (!out_valid || !out_vals) {
        return 3;
    }
    for (uint32_t row = 0; row < nrows; row++) {
        int a_null = !bit_set(valid[0], row);
        int b_null = !bit_set(valid[1], row);
        int32_t a = vals[0][row];
        int32_t b = vals[1][row];
        int32_t result = 0;
        int result_null = 1;
        if (a_null || b_null) {
            result_null = 1;
            result = 0;
        } else if (a > 100 && b < 50) {
            int32_t sum;
            if (__builtin_add_overflow(a, b, &sum)) {
                goto overflow;
            }
            result_null = 0;
            result = sum;
        } else {
            int32_t diff;
            if (__builtin_sub_overflow(a, b, &diff)) {
                goto overflow;
            }
            result_null = 0;
            result = diff;
        }
        out_vals[row] = result_null ? 0 : result;
        if (!result_null) {
            set_bit(out_valid, row);
        }
    }
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t2);
    }

    FILE *out = fopen(argv[2], "wb");
    if (!out) {
        return 3;
    }
    uint32_t status = 0;
    fwrite("RSO1", 1, 4, out);
    fwrite(&status, 4, 1, out);
    fwrite(&nrows, 4, 1, out);
    uint8_t dtype = 1;
    fwrite(&dtype, 1, 1, out);
    fwrite(out_valid, 1, valid_len, out);
    fwrite(out_vals, 4, nrows, out);
    fclose(out);
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t3);
        fprintf(stderr, "read=%.9f loop=%.9f write=%.9f\n",
                ns_seconds(t0, t1), ns_seconds(t1, t2), ns_seconds(t2, t3));
    }
    free(bytes);
    free(out_valid);
    free(out_vals);
    return 0;
overflow: {
    FILE *err = fopen(argv[2], "wb");
    if (!err) {
        return 3;
    }
    uint32_t status = 1;
    uint32_t zero = 0;
    fwrite("RSO1", 1, 4, err);
    fwrite(&status, 4, 1, err);
    fwrite(&zero, 4, 1, err);
    fclose(err);
    free(bytes);
    free(out_valid);
    free(out_vals);
    return 10;
}
}
