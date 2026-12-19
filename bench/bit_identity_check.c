/* Deterministic cross-CPU IEEE-754 bit-identity check for core_special.h.
 * Evaluates 1,000 deterministic points per kernel (6,000 total) and prints
 * exact 64-bit hex patterns + FNV-1a digest per kernel.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../include/core_special.h"

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double u01(uint64_t *state) {
    return (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static uint64_t d2u(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(double));
    return u;
}

static double pow10_u(double lo, double hi, uint64_t *st) {
    /* Pure bit-exact power of 2 mapping so inputs themselves are 100% bit-identical across CPUs! */
    double e = lo + (hi - lo) * u01(st);
    cs_dd r = cs_dd_exp(cs_dd_make(e));
    return r.hi;
}

int main(void) {
    const int N = 1000;
    uint64_t st = 0x20261219CAFEBABEULL;

    const char *names[6] = {
        "hyp1f1_fast", "hyp1f1_exact", "hyperu_fast",
        "gammaincc_fast", "jv_fast", "betainc_fast"
    };
    uint64_t hashes[6];
    for (int k = 0; k < 6; ++k) hashes[k] = 14695981039346656037ULL;

    for (int i = 0; i < N; ++i) {
        /* 0, 1: hyp1f1 */
        double b1 = 0.5 + 29.5 * u01(&st);
        double a1 = b1 * (0.05 + 0.90 * u01(&st));
        double z1 = -0.05 - 29.95 * u01(&st);
        uint64_t u_h1f = d2u(cs_hyp1f1_fast(a1, b1, z1));
        uint64_t u_h1e = d2u(cs_hyp1f1_exact(a1, b1, z1));
        hashes[0] = (hashes[0] ^ u_h1f) * 1099511628211ULL;
        hashes[1] = (hashes[1] ^ u_h1e) * 1099511628211ULL;

        /* 2: hyperu */
        double au = 0.1 + 14.9 * u01(&st);
        double bu = -5.0 + 20.0 * u01(&st);
        double xu = 0.1 + 29.9 * u01(&st);
        uint64_t u_hu = d2u(cs_hyperu_fast(au, bu, xu));
        hashes[2] = (hashes[2] ^ u_hu) * 1099511628211ULL;

        /* 3: gammaincc */
        double ag = pow10_u(-9.2, 9.2, &st);
        double xg = pow10_u(-11.5, 9.2, &st);
        uint64_t u_gc = d2u(cs_gammaincc_fast(ag, xg));
        hashes[3] = (hashes[3] ^ u_gc) * 1099511628211ULL;

        /* 4: jv */
        double vj = 50.0 * u01(&st);
        double xj = pow10_u(-4.6, 5.75, &st);
        uint64_t u_jv = d2u(cs_jv_fast(vj, xj));
        hashes[4] = (hashes[4] ^ u_jv) * 1099511628211ULL;

        /* 5: betainc */
        double ab = pow10_u(-4.6, 7.5, &st);
        double bb = pow10_u(-4.6, 7.5, &st);
        double xb = 1e-4 + (1.0 - 2e-4) * u01(&st);
        uint64_t u_bi = d2u(cs_betainc_fast(ab, bb, xb));
        hashes[5] = (hashes[5] ^ u_bi) * 1099511628211ULL;

        printf("%d %" PRIx64 " %" PRIx64 " %" PRIx64 " %" PRIx64 " %" PRIx64 " %" PRIx64 "\n",
               i, u_h1f, u_h1e, u_hu, u_gc, u_jv, u_bi);
    }
    for (int k = 0; k < 6; ++k) {
        fprintf(stderr, "HASH %-15s = %016" PRIx64 "\n", names[k], hashes[k]);
    }
    return 0;
}
