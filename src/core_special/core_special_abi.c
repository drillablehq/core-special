#include "../../include/core_special.h"

void cs_hyp1f1_fast_batch(int n, const double *a, const double *b, const double *z, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_hyp1f1_fast(a[i], b[i], z[i]);
}

void cs_hyp1f1_exact_batch(int n, const double *a, const double *b, const double *z, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_hyp1f1_exact(a[i], b[i], z[i]);
}

void cs_hyperu_fast_batch(int n, const double *a, const double *b, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_hyperu_fast(a[i], b[i], x[i]);
}

void cs_gammainc_fast_batch(int n, const double *a, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_gammainc_fast(a[i], x[i]);
}

void cs_gammaincc_fast_batch(int n, const double *a, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_gammaincc_fast(a[i], x[i]);
}

void cs_gammaincinv_fast_batch(int n, const double *a, const double *p, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_gammaincinv_fast(a[i], p[i]);
}

void cs_gammainccinv_fast_batch(int n, const double *a, const double *q, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_gammainccinv_fast(a[i], q[i]);
}

void cs_jv_fast_batch(int n, const double *v, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_jv_fast(v[i], x[i]);
}

void cs_betainc_fast_batch(int n, const double *a, const double *b, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_betainc_fast(a[i], b[i], x[i]);
}

void cs_betaincinv_fast_batch(int n, const double *a, const double *b, const double *p, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_betaincinv_fast(a[i], b[i], p[i]);
}

void cs_j0_batch(int n, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_j0(x[i]);
}

void cs_j1_batch(int n, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_j1(x[i]);
}

void cs_y0_batch(int n, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_y0(x[i]);
}

void cs_y1_batch(int n, const double *x, double *out) {
    for (int i = 0; i < n; ++i) out[i] = cs_y1(x[i]);
}
