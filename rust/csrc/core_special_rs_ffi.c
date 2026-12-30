#include <stdint.h>
#include "core_special.h"

double cs_rs_hyp1f1_fast_s(double a, double b, double z, uint8_t *st) {
    return cs_hyp1f1_fast_s(a, b, z, st);
}
double cs_rs_hyp1f1_exact_s(double a, double b, double z, uint8_t *st) {
    return cs_hyp1f1_exact_s(a, b, z, st);
}
double cs_rs_hyperu_s(double a, double b, double x, uint8_t *st) {
    return cs_hyperu_fast_s(a, b, x, st);
}
double cs_rs_gammainc_s(double a, double x, uint8_t *st) {
    return cs_gammainc_fast_s(a, x, st);
}
double cs_rs_gammaincc_s(double a, double x, uint8_t *st) {
    return cs_gammaincc_fast_s(a, x, st);
}
double cs_rs_gammaincinv_s(double a, double p, uint8_t *st) {
    return cs_gammaincinv_fast_s(a, p, st);
}
double cs_rs_gammainccinv_s(double a, double q, uint8_t *st) {
    return cs_gammainccinv_fast_s(a, q, st);
}
double cs_rs_jv_s(double v, double x, uint8_t *st) {
    return cs_jv_fast_s(v, x, st);
}
double cs_rs_betainc_s(double a, double b, double x, uint8_t *st) {
    return cs_betainc_fast_s(a, b, x, st);
}
double cs_rs_betaincinv_s(double a, double b, double p, uint8_t *st) {
    return cs_betaincinv_fast_s(a, b, p, st);
}
double cs_rs_j0_s(double x, uint8_t *st) {
    return cs_j0_s(x, st);
}
double cs_rs_j1_s(double x, uint8_t *st) {
    return cs_j1_s(x, st);
}
double cs_rs_y0_s(double x, uint8_t *st) {
    return cs_y0_s(x, st);
}
double cs_rs_y1_s(double x, uint8_t *st) {
    return cs_y1_s(x, st);
}
