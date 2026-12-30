/* Deterministic cross-CPU IEEE-754 bit-identity check for zero-anchored Bessel kernels
 * (`cs_j0`, `cs_j1`, `cs_y0`, `cs_y1`). Evaluates 1,000 deterministic points per kernel
 * (4,000 total) spanning tiny, near-zero, [0.5, 64], and large regimes.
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

int main(void) {
    const int N = 1000;
    uint64_t st = 0x20261230BEEFCAFEULL;
    const char *names[4] = { "j0", "j1", "y0", "y1" };
    uint64_t hashes[4];
    for (int k = 0; k < 4; ++k) hashes[k] = 14695981039346656037ULL;

    /* Include exact near-zero probes for all 4 functions in first 40 indices */
    static const double zero_probes[4] = {
        2.4048255576957728, /* j0 first zero */
        3.8317059702075125, /* j1 first zero */
        0.8935769662791675, /* y0 first zero */
        2.1971413260310170  /* y1 first zero */
    };

    for (int i = 0; i < N; ++i) {
        double x0, x1, x2, x3;
        if (i < 40) {
            double delta = (double)(i - 20) * 1e-14;
            x0 = zero_probes[0] + delta;
            x1 = zero_probes[1] + delta;
            x2 = zero_probes[2] + delta;
            x3 = zero_probes[3] + delta;
        } else if (i < 140) {
            x0 = 1e-10 + 1.5 * u01(&st);
            x1 = 1e-10 + 2.0 * u01(&st);
            x2 = 1e-10 + 1.0 * u01(&st);
            x3 = 1e-10 + 1.0 * u01(&st);
        } else if (i < 840) {
            x0 = 0.5 + 63.5 * u01(&st);
            x1 = 0.5 + 63.5 * u01(&st);
            x2 = 0.5 + 63.5 * u01(&st);
            x3 = 0.5 + 63.5 * u01(&st);
        } else {
            x0 = 64.0 + 10000.0 * u01(&st);
            x1 = 64.0 + 10000.0 * u01(&st);
            x2 = 64.0 + 10000.0 * u01(&st);
            x3 = 64.0 + 10000.0 * u01(&st);
        }
        uint64_t u0 = d2u(cs_j0(x0));
        uint64_t u1 = d2u(cs_j1(x1));
        uint64_t u2 = d2u(cs_y0(x2));
        uint64_t u3 = d2u(cs_y1(x3));
        hashes[0] = (hashes[0] ^ u0) * 1099511628211ULL;
        hashes[1] = (hashes[1] ^ u1) * 1099511628211ULL;
        hashes[2] = (hashes[2] ^ u2) * 1099511628211ULL;
        hashes[3] = (hashes[3] ^ u3) * 1099511628211ULL;
    }
    for (int k = 0; k < 4; ++k) {
        printf("HASH %-4s = %016" PRIx64 "\n", names[k], hashes[k]);
    }
    return 0;
}
