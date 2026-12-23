/* 8-wide AVX2 fused C reference for INT32 ANSI add.
 *
 * Same RSK1/RSO1 contract and single-buffer syscall I/O as native_add.c.
 * Every 8-row chunk, including mixed-NULL, uses masked AVX2. Invalid lanes
 * are zeroed and never trip the overflow check.
 * Compile with: gcc -O3 -march=native -static -o native_add_simd native_add_simd.c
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
static inline __m256i mask8_from_bits(uint8_t m) {
    const __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i bits = _mm256_srlv_epi32(_mm256_set1_epi32((int)m), idx);
    return _mm256_cmpgt_epi32(
        _mm256_and_si256(bits, _mm256_set1_epi32(1)),
        _mm256_setzero_si256()
    );
}

static int masked8_add(const int32_t *a, const int32_t *b, int32_t *out, uint8_t m) {
    __m256i va = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)b);
    __m256i sum = _mm256_add_epi32(va, vb);
    __m256i of = _mm256_andnot_si256(
        _mm256_xor_si256(va, vb),
        _mm256_xor_si256(va, sum)
    );
    int of_bits = _mm256_movemask_ps(_mm256_castsi256_ps(of));
    if (of_bits & (int)m) {
        return 1;
    }
    _mm256_storeu_si256((__m256i *)out, _mm256_and_si256(sum, mask8_from_bits(m)));
    return 0;
}
#else
static int masked8_add(const int32_t *a, const int32_t *b, int32_t *out, uint8_t m) {
    for (int i = 0; i < 8; i++) {
        int a_null = ((m >> i) & 1) == 0;
        int dummy_null = 0;
        if (scalar_add_row(a_null, 0, a[i], b[i], &out[i], &dummy_null)) {
            return 1;
        }
        if (a_null) {
            out[i] = 0;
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
    size_t out_len = 0;
    uint8_t *out_valid = NULL;
    int32_t *out_vals = NULL;
    uint8_t *out = alloc_rso1_i32(nrows, &out_len, &out_valid, &out_vals);
    if (!out) {
        free(bytes);
        return 3;
    }
    uint32_t row = 0;
    uint32_t n8 = nrows & ~7u;
    for (; row < n8; row += 8) {
        uint32_t bi = row / 8;
        uint8_t m = (uint8_t)(valid0[bi] & valid1[bi]);
        if (masked8_add(vals0 + row, vals1 + row, out_vals + row, m)) {
            goto overflow;
        }
        out_valid[bi] = m;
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
    if (write_all(argv[2], out, out_len) != 0) {
        free(bytes);
        free(out);
        return 3;
    }
    if (timed) {
        clock_gettime(CLOCK_MONOTONIC, &t3);
        fprintf(stderr, "read=%.9f loop=%.9f write=%.9f\n",
                ns_seconds(t0, t1), ns_seconds(t1, t2), ns_seconds(t2, t3));
    }
    free(bytes);
    free(out);
    return 0;
overflow:
    write_overflow(argv[2]);
    free(bytes);
    free(out);
    return 10;
}
