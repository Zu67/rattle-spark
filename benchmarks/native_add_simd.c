/* 8-wide AVX2 fused C reference for INT32 ANSI add.
 *
 * Same RSK1/RSO1 contract and syscall I/O as native_add.c. Compile with:
 *   gcc -O3 -march=native -static -o native_add_simd native_add_simd.c
 */
#include "native_io.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static int scalar_add_row(
    int a_null,
    int b_null,
    int32_t a,
    int32_t b,
    int32_t *out,
    int *out_null
) {
    if (a_null || b_null) {
        *out = 0;
        *out_null = 1;
        return 0;
    }
    int32_t sum;
    if (__builtin_add_overflow(a, b, &sum)) {
        return 1;
    }
    *out = sum;
    *out_null = 0;
    return 0;
}

#if defined(__AVX2__)
static int dense8_add(const int32_t *a, const int32_t *b, int32_t *out) {
    __m256i va = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)b);
    __m256i sum = _mm256_add_epi32(va, vb);
    __m256i of = _mm256_srai_epi32(
        _mm256_andnot_si256(_mm256_xor_si256(va, vb), _mm256_xor_si256(va, sum)),
        31
    );
    if (!_mm256_testz_si256(of, of)) {
        return 1;
    }
    _mm256_storeu_si256((__m256i *)out, sum);
    return 0;
}
#else
static int dense8_add(const int32_t *a, const int32_t *b, int32_t *out) {
    for (int i = 0; i < 8; i++) {
        int dummy_null = 0;
        if (scalar_add_row(0, 0, a[i], b[i], &out[i], &dummy_null)) {
            return 1;
        }
    }
    return 0;
}
#endif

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
    uint32_t row = 0;
    uint32_t n8 = nrows & ~7u;
    for (; row < n8; row += 8) {
        uint8_t av = valid0[row / 8];
        uint8_t bv = valid1[row / 8];
        if (av == 0xFFu && bv == 0xFFu) {
            if (dense8_add(vals0 + row, vals1 + row, out_vals + row)) {
                goto overflow;
            }
            out_valid[row / 8] = 0xFFu;
        } else {
            for (uint32_t i = 0; i < 8; i++) {
                uint32_t r = row + i;
                int32_t result = 0;
                int result_null = 1;
                if (scalar_add_row(
                        !bit_set(valid0, r),
                        !bit_set(valid1, r),
                        vals0[r],
                        vals1[r],
                        &result,
                        &result_null
                    )) {
                    goto overflow;
                }
                out_vals[r] = result_null ? 0 : result;
                if (!result_null) {
                    set_bit(out_valid, r);
                }
            }
        }
    }
    for (; row < nrows; row++) {
        int32_t result = 0;
        int result_null = 1;
        if (scalar_add_row(
                !bit_set(valid0, row),
                !bit_set(valid1, row),
                vals0[row],
                vals1[row],
                &result,
                &result_null
            )) {
            goto overflow;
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
