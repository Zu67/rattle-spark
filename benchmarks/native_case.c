/* Fused scalar C baseline for the Milestone 1 CASE query.
 *
 * Syscall I/O (open/fstat/read + one write). Compile with:
 *   gcc -O3 -march=native -static -o native_case native_case.c
 */
#include "native_io.h"

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        return 2;
    }
    int timed = argc == 4 && strcmp(argv[3], "--time") == 0;
    struct timespec t0, t1, t2, t3;
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
    }
    size_t size = 0;
    uint8_t *bytes = read_all(argv[1], &size);
    if (!bytes) {
        return 3;
    }
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
    }
    uint32_t nrows = 0;
    const uint8_t *valid0 = NULL;
    const uint8_t *valid1 = NULL;
    const int32_t *vals0 = NULL;
    const int32_t *vals1 = NULL;
    int rc = parse_rsk1_i32x2(bytes, size, &nrows, &valid0, &valid1, &vals0, &vals1);
    if (rc != 0) {
        free(bytes);
        return rc;
    }
    size_t valid_len = ((size_t)nrows + 7) / 8;
    uint8_t *out_valid = (uint8_t *)calloc(valid_len, 1);
    int32_t *out_vals = (int32_t *)malloc((size_t)nrows * 4);
    if (!out_valid || !out_vals) {
        free(bytes);
        free(out_valid);
        free(out_vals);
        return 3;
    }
    for (uint32_t row = 0; row < nrows; row++) {
        int a_null = !bit_set(valid0, row);
        int b_null = !bit_set(valid1, row);
        int32_t a = vals0[row];
        int32_t b = vals1[row];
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
    size_t out_len = 0;
    uint8_t *out = pack_rso1_i32(nrows, out_valid, out_vals, &out_len);
    if (!out || write_all(argv[2], out, out_len) != 0) {
        free(bytes);
        free(out_valid);
        free(out_vals);
        free(out);
        return 3;
    }
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t3);
        fprintf(stderr, "read=%.9f loop=%.9f write=%.9f\n",
                ns_seconds(t0, t1), ns_seconds(t1, t2), ns_seconds(t2, t3));
    }
    free(bytes);
    free(out_valid);
    free(out_vals);
    free(out);
    return 0;
overflow:
    write_overflow(argv[2]);
    free(bytes);
    free(out_valid);
    free(out_vals);
    return 10;
}
