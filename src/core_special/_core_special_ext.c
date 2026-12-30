/* _core_special_ext.c — Native CPython C99 extension for core-special (zero ctypes, zero runtime cc,
 * zero NumPy C-API ABI coupling via PEP 3118 buffer protocol).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "../../include/core_special.h"

static int get_f64_buf(PyObject *obj, Py_buffer *view, const double **ptr, Py_ssize_t *n) {
    if (PyObject_GetBuffer(obj, view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) return -1;
    if (!view->format || view->format[0] != 'd' || view->itemsize != (Py_ssize_t)sizeof(double)) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_TypeError, "Expected C-contiguous float64 buffer");
        return -1;
    }
    *ptr = (const double *)view->buf;
    *n = view->len / (Py_ssize_t)sizeof(double);
    return 0;
}

static int get_f64_mut(PyObject *obj, Py_buffer *view, double **ptr, Py_ssize_t *n) {
    if (PyObject_GetBuffer(obj, view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) return -1;
    if (!view->format || view->format[0] != 'd' || view->itemsize != (Py_ssize_t)sizeof(double)) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_TypeError, "Expected writable C-contiguous float64 buffer");
        return -1;
    }
    *ptr = (double *)view->buf;
    *n = view->len / (Py_ssize_t)sizeof(double);
    return 0;
}

static int get_u8_mut(PyObject *obj, Py_buffer *view, uint8_t **ptr, Py_ssize_t *n) {
    if (PyObject_GetBuffer(obj, view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) return -1;
    if (!view->format || (view->format[0] != 'B' && view->format[0] != 'b') || view->itemsize != 1) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_TypeError, "Expected writable C-contiguous uint8 buffer");
        return -1;
    }
    *ptr = (uint8_t *)view->buf;
    *n = view->len;
    return 0;
}

#define DEFINE_BATCH_3(NAME, FN, FNS) \
static PyObject *py_##NAME##_batch(PyObject *self, PyObject *args) { \
    (void)self; \
    PyObject *oa, *ob, *oc, *oout, *ost = Py_None; \
    if (!PyArg_ParseTuple(args, "OOOO|O", &oa, &ob, &oc, &oout, &ost)) return NULL; \
    Py_buffer va, vb, vc, vout, vst; \
    const double *pa, *pb, *pc; double *pout; uint8_t *pst = NULL; \
    Py_ssize_t na, nb, nc, nout, nst = 0; \
    if (get_f64_buf(oa, &va, &pa, &na) != 0) return NULL; \
    if (get_f64_buf(ob, &vb, &pb, &nb) != 0) { PyBuffer_Release(&va); return NULL; } \
    if (get_f64_buf(oc, &vc, &pc, &nc) != 0) { PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL; } \
    if (get_f64_mut(oout, &vout, &pout, &nout) != 0) { PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc); return NULL; } \
    int has_st = (ost != Py_None); \
    if (has_st && get_u8_mut(ost, &vst, &pst, &nst) != 0) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc); PyBuffer_Release(&vout); return NULL; \
    } \
    if (na != nb || na != nc || na != nout || (has_st && na != nst)) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc); PyBuffer_Release(&vout); \
        if (has_st) PyBuffer_Release(&vst); \
        PyErr_SetString(PyExc_ValueError, "Buffer length mismatch"); \
        return NULL; \
    } \
    if (has_st) { \
        for (Py_ssize_t i = 0; i < na; ++i) pout[i] = FNS(pa[i], pb[i], pc[i], &pst[i]); \
        PyBuffer_Release(&vst); \
    } else { \
        for (Py_ssize_t i = 0; i < na; ++i) pout[i] = FN(pa[i], pb[i], pc[i]); \
    } \
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc); PyBuffer_Release(&vout); \
    Py_RETURN_NONE; \
} \
static PyObject *py_##NAME##_scalar(PyObject *self, PyObject *args) { \
    (void)self; \
    double a, b, c; int want_st = 0; \
    if (!PyArg_ParseTuple(args, "ddd|p", &a, &b, &c, &want_st)) return NULL; \
    if (want_st) { \
        uint8_t st = 0; \
        double r = FNS(a, b, c, &st); \
        return Py_BuildValue("(dB)", r, st); \
    } \
    return PyFloat_FromDouble(FN(a, b, c)); \
}

#define DEFINE_BATCH_2(NAME, FN, FNS) \
static PyObject *py_##NAME##_batch(PyObject *self, PyObject *args) { \
    (void)self; \
    PyObject *oa, *ob, *oout, *ost = Py_None; \
    if (!PyArg_ParseTuple(args, "OOO|O", &oa, &ob, &oout, &ost)) return NULL; \
    Py_buffer va, vb, vout, vst; \
    const double *pa, *pb; double *pout; uint8_t *pst = NULL; \
    Py_ssize_t na, nb, nout, nst = 0; \
    if (get_f64_buf(oa, &va, &pa, &na) != 0) return NULL; \
    if (get_f64_buf(ob, &vb, &pb, &nb) != 0) { PyBuffer_Release(&va); return NULL; } \
    if (get_f64_mut(oout, &vout, &pout, &nout) != 0) { PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL; } \
    int has_st = (ost != Py_None); \
    if (has_st && get_u8_mut(ost, &vst, &pst, &nst) != 0) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vout); return NULL; \
    } \
    if (na != nb || na != nout || (has_st && na != nst)) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vout); \
        if (has_st) PyBuffer_Release(&vst); \
        PyErr_SetString(PyExc_ValueError, "Buffer length mismatch"); \
        return NULL; \
    } \
    if (has_st) { \
        for (Py_ssize_t i = 0; i < na; ++i) pout[i] = FNS(pa[i], pb[i], &pst[i]); \
        PyBuffer_Release(&vst); \
    } else { \
        for (Py_ssize_t i = 0; i < na; ++i) pout[i] = FN(pa[i], pb[i]); \
    } \
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vout); \
    Py_RETURN_NONE; \
} \
static PyObject *py_##NAME##_scalar(PyObject *self, PyObject *args) { \
    (void)self; \
    double a, b; int want_st = 0; \
    if (!PyArg_ParseTuple(args, "dd|p", &a, &b, &want_st)) return NULL; \
    if (want_st) { \
        uint8_t st = 0; \
        double r = FNS(a, b, &st); \
        return Py_BuildValue("(dB)", r, st); \
    } \
    return PyFloat_FromDouble(FN(a, b)); \
}

#define DEFINE_BATCH_1(NAME, FN, FNS) \
static PyObject *py_##NAME##_batch(PyObject *self, PyObject *args) { \
    (void)self; \
    PyObject *oa, *oout, *ost = Py_None; \
    if (!PyArg_ParseTuple(args, "OO|O", &oa, &oout, &ost)) return NULL; \
    Py_buffer va, vout, vst; \
    const double *pa; double *pout; uint8_t *pst = NULL; \
    Py_ssize_t na, nout, nst = 0; \
    if (get_f64_buf(oa, &va, &pa, &na) != 0) return NULL; \
    if (get_f64_mut(oout, &vout, &pout, &nout) != 0) { PyBuffer_Release(&va); return NULL; } \
    int has_st = (ost != Py_None); \
    if (has_st && get_u8_mut(ost, &vst, &pst, &nst) != 0) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vout); return NULL; \
    } \
    if (na != nout || (has_st && na != nst)) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vout); \
        if (has_st) PyBuffer_Release(&vst); \
        PyErr_SetString(PyExc_ValueError, "Buffer length mismatch"); \
        return NULL; \
    } \
    if (has_st) { \
        for (Py_ssize_t i = 0; i < na; ++i) pout[i] = FNS(pa[i], &pst[i]); \
        PyBuffer_Release(&vst); \
    } else { \
        for (Py_ssize_t i = 0; i < na; ++i) pout[i] = FN(pa[i]); \
    } \
    PyBuffer_Release(&va); PyBuffer_Release(&vout); \
    Py_RETURN_NONE; \
} \
static PyObject *py_##NAME##_scalar(PyObject *self, PyObject *args) { \
    (void)self; \
    double a; int want_st = 0; \
    if (!PyArg_ParseTuple(args, "d|p", &a, &want_st)) return NULL; \
    if (want_st) { \
        uint8_t st = 0; \
        double r = FNS(a, &st); \
        return Py_BuildValue("(dB)", r, st); \
    } \
    return PyFloat_FromDouble(FN(a)); \
}

DEFINE_BATCH_3(hyp1f1_fast, cs_hyp1f1_fast, cs_hyp1f1_fast_s)
DEFINE_BATCH_3(hyp1f1_exact, cs_hyp1f1_exact, cs_hyp1f1_exact_s)
DEFINE_BATCH_3(hyperu, cs_hyperu_fast, cs_hyperu_fast_s)
DEFINE_BATCH_2(gammainc, cs_gammainc_fast, cs_gammainc_fast_s)
DEFINE_BATCH_2(gammaincc, cs_gammaincc_fast, cs_gammaincc_fast_s)
DEFINE_BATCH_2(gammaincinv, cs_gammaincinv_fast, cs_gammaincinv_fast_s)
DEFINE_BATCH_2(gammainccinv, cs_gammainccinv_fast, cs_gammainccinv_fast_s)
DEFINE_BATCH_2(jv, cs_jv_fast, cs_jv_fast_s)
DEFINE_BATCH_3(betainc, cs_betainc_fast, cs_betainc_fast_s)
DEFINE_BATCH_3(betaincinv, cs_betaincinv_fast, cs_betaincinv_fast_s)
DEFINE_BATCH_1(j0, cs_j0, cs_j0_s)
DEFINE_BATCH_1(j1, cs_j1, cs_j1_s)
DEFINE_BATCH_1(y0, cs_y0, cs_y0_s)
DEFINE_BATCH_1(y1, cs_y1, cs_y1_s)

static PyMethodDef CoreSpecialMethods[] = {
    {"hyp1f1_fast_batch",  py_hyp1f1_fast_batch,  METH_VARARGS, "Batch hyp1f1 fast kernel"},
    {"hyp1f1_fast_scalar", py_hyp1f1_fast_scalar, METH_VARARGS, "Scalar hyp1f1 fast kernel"},
    {"hyp1f1_exact_batch",  py_hyp1f1_exact_batch,  METH_VARARGS, "Batch hyp1f1 exact kernel"},
    {"hyp1f1_exact_scalar", py_hyp1f1_exact_scalar, METH_VARARGS, "Scalar hyp1f1 exact kernel"},
    {"hyperu_batch",  py_hyperu_batch,  METH_VARARGS, "Batch hyperu kernel"},
    {"hyperu_scalar", py_hyperu_scalar, METH_VARARGS, "Scalar hyperu kernel"},
    {"gammainc_batch",  py_gammainc_batch,  METH_VARARGS, "Batch gammainc kernel"},
    {"gammainc_scalar", py_gammainc_scalar, METH_VARARGS, "Scalar gammainc kernel"},
    {"gammaincc_batch",  py_gammaincc_batch,  METH_VARARGS, "Batch gammaincc kernel"},
    {"gammaincc_scalar", py_gammaincc_scalar, METH_VARARGS, "Scalar gammaincc kernel"},
    {"gammaincinv_batch",  py_gammaincinv_batch,  METH_VARARGS, "Batch gammaincinv kernel"},
    {"gammaincinv_scalar", py_gammaincinv_scalar, METH_VARARGS, "Scalar gammaincinv kernel"},
    {"gammainccinv_batch",  py_gammainccinv_batch,  METH_VARARGS, "Batch gammainccinv kernel"},
    {"gammainccinv_scalar", py_gammainccinv_scalar, METH_VARARGS, "Scalar gammainccinv kernel"},
    {"jv_batch",  py_jv_batch,  METH_VARARGS, "Batch jv kernel"},
    {"jv_scalar", py_jv_scalar, METH_VARARGS, "Scalar jv kernel"},
    {"betainc_batch",  py_betainc_batch,  METH_VARARGS, "Batch betainc kernel"},
    {"betainc_scalar", py_betainc_scalar, METH_VARARGS, "Scalar betainc kernel"},
    {"betaincinv_batch",  py_betaincinv_batch,  METH_VARARGS, "Batch betaincinv kernel"},
    {"betaincinv_scalar", py_betaincinv_scalar, METH_VARARGS, "Scalar betaincinv kernel"},
    {"j0_batch",  py_j0_batch,  METH_VARARGS, "Batch zero-anchored j0 kernel"},
    {"j0_scalar", py_j0_scalar, METH_VARARGS, "Scalar zero-anchored j0 kernel"},
    {"j1_batch",  py_j1_batch,  METH_VARARGS, "Batch zero-anchored j1 kernel"},
    {"j1_scalar", py_j1_scalar, METH_VARARGS, "Scalar zero-anchored j1 kernel"},
    {"y0_batch",  py_y0_batch,  METH_VARARGS, "Batch zero-anchored y0 kernel"},
    {"y0_scalar", py_y0_scalar, METH_VARARGS, "Scalar zero-anchored y0 kernel"},
    {"y1_batch",  py_y1_batch,  METH_VARARGS, "Batch zero-anchored y1 kernel"},
    {"y1_scalar", py_y1_scalar, METH_VARARGS, "Scalar zero-anchored y1 kernel"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef corespecialmodule = {
    PyModuleDef_HEAD_INIT,
    "_core_special_ext",
    "Native C99 special-function kernels for core-special.",
    -1,
    CoreSpecialMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__core_special_ext(void) {
    PyObject *m = PyModule_Create(&corespecialmodule);
    if (!m) return NULL;
    PyModule_AddIntConstant(m, "STATUS_OK", CS_STATUS_OK);
    PyModule_AddIntConstant(m, "STATUS_DOMAIN_UNSUPPORTED", CS_STATUS_DOMAIN_UNSUPPORTED);
    PyModule_AddIntConstant(m, "STATUS_OVERFLOW", CS_STATUS_OVERFLOW);
    PyModule_AddIntConstant(m, "STATUS_UNDERFLOW", CS_STATUS_UNDERFLOW);
    PyModule_AddIntConstant(m, "STATUS_NAN_INPUT", CS_STATUS_NAN_INPUT);
    return m;
}
