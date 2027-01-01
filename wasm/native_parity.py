#!/usr/bin/env python3
"""Run every `bw_*` export in the native `blearn_wasm.so` cdylib and dump exact raw bytes.

Used by `wasm/verify_step_b.mjs` to assert bit-for-bit native-vs-WASM parity across all
exported ABI functions (both `--opt 3` and `--opt z` builds).
"""
import ctypes as ct
import json
import math
import struct
import sys
import numpy as np


def sl_u8(data: bytes):
    if not data:
        return ct.c_void_p(0), ct.c_size_t(0)
    buf = ct.create_string_buffer(data, len(data))
    return buf, ct.cast(buf, ct.c_void_p), ct.c_size_t(len(data))


def sl_arr(arr: np.ndarray):
    if arr.size == 0:
        return ct.c_void_p(0), ct.c_size_t(0)
    return ct.c_void_p(arr.ctypes.data), ct.c_size_t(arr.size)


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: native_parity.py <path/to/blearn_wasm.so>")
    lib = ct.CDLL(sys.argv[1])

    # Declare exact C ABI signatures matching `wasm/src/lib.blood` on 64-bit native.
    lib.bw_abi_version.restype = ct.c_uint32
    lib.bw_ctx_new.restype = ct.c_uint64
    lib.bw_ctx_free.argtypes = [ct.c_uint64]
    lib.bw_ctx_free.restype = ct.c_uint32
    lib.bw_ctx_stats.argtypes = [ct.c_uint64]
    lib.bw_ctx_stats.restype = ct.c_uint32
    lib.bw_result_len.argtypes = [ct.c_uint64]
    lib.bw_result_len.restype = ct.c_uint32
    lib.bw_result_copy.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t]
    lib.bw_result_copy.restype = ct.c_uint32
    lib.bw_error_len.argtypes = [ct.c_uint64]
    lib.bw_error_len.restype = ct.c_uint32
    lib.bw_error_copy.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t]
    lib.bw_error_copy.restype = ct.c_uint32

    lib.bw_dataset_from_csv.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_uint32]
    lib.bw_dataset_from_csv.restype = ct.c_uint32
    lib.bw_dataset_from_matrix.argtypes = [
        ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.c_size_t,
    ]
    lib.bw_dataset_from_matrix.restype = ct.c_uint32
    lib.bw_dataset_free.argtypes = [ct.c_uint64, ct.c_uint64]
    lib.bw_dataset_free.restype = ct.c_uint32
    lib.bw_dataset_set_cell.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.c_uint32, ct.c_double]
    lib.bw_dataset_set_cell.restype = ct.c_uint32
    lib.bw_dataset_add_row.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_void_p, ct.c_size_t]
    lib.bw_dataset_add_row.restype = ct.c_uint32
    lib.bw_dataset_remove_row.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint32]
    lib.bw_dataset_remove_row.restype = ct.c_uint32
    lib.bw_dataset_get_col.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint32]
    lib.bw_dataset_get_col.restype = ct.c_uint32
    lib.bw_dataset_extract_int_col.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint32]
    lib.bw_dataset_extract_int_col.restype = ct.c_uint32
    lib.bw_dataset_col_stats.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint32]
    lib.bw_dataset_col_stats.restype = ct.c_uint32
    lib.bw_dataset_col_summary.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.c_uint32, ct.c_uint32]
    lib.bw_dataset_col_summary.restype = ct.c_uint32
    lib.bw_dataset_correlate.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.c_uint32, ct.c_uint32]
    lib.bw_dataset_correlate.restype = ct.c_uint32
    lib.bw_dataset_cv.argtypes = [
        ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.c_int32, ct.c_int32, ct.c_uint32, ct.c_uint32, ct.c_uint64,
    ]
    lib.bw_dataset_cv.restype = ct.c_uint32

    lib.bw_describe.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_void_p, ct.c_size_t]
    lib.bw_describe.restype = ct.c_uint32
    lib.bw_histogram.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_uint32]
    lib.bw_histogram.restype = ct.c_uint32
    lib.bw_boxplot.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t]
    lib.bw_boxplot.restype = ct.c_uint32
    lib.bw_pearsonr.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.bw_pearsonr.restype = ct.c_uint32
    lib.bw_spearmanr.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.bw_spearmanr.restype = ct.c_uint32
    lib.bw_rankdata.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t]
    lib.bw_rankdata.restype = ct.c_uint32
    lib.bw_split_assign.argtypes = [
        ct.c_uint64, ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_uint32, ct.c_uint64,
    ]
    lib.bw_split_assign.restype = ct.c_uint32
    lib.bw_cv_summary.argtypes = [
        ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_uint32,
        ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
    ]
    lib.bw_cv_summary.restype = ct.c_uint32

    ctx = lib.bw_ctx_new()
    assert ctx != 0

    def read_res():
        n = lib.bw_result_len(ctx)
        if n == 0:
            return b""
        buf = ct.create_string_buffer(n)
        copied = lib.bw_result_copy(ctx, ct.cast(buf, ct.c_void_p), ct.c_size_t(n))
        assert copied == n
        return buf.raw

    def read_err():
        n = lib.bw_error_len(ctx)
        if n == 0:
            return b""
        buf = ct.create_string_buffer(n)
        copied = lib.bw_error_copy(ctx, ct.cast(buf, ct.c_void_p), ct.c_size_t(n))
        assert copied == n
        return buf.raw

    out = {}

    def record(name, status, skip_handle_prefix=False):
        if status == 0:
            raw = read_res()
            out[name] = {
                "status": int(status),
                "hex": (raw[8:] if skip_handle_prefix else raw).hex(),
            }
            return raw
        else:
            raw = read_err()
            out[name] = {"status": int(status), "hex": raw.hex()}
            return raw

    # Shared deterministic test fixtures (must match `wasm/verify_step_b.mjs` identically)
    csv_text = (
        "x,y,cls,grp\n"
        "-10.5,2.25,0,100\n"
        "0.0,4.5,0,100\n"
        "1.25,4.5,1,200\n"
        "3.5,8.75,1,200\n"
        "4.0,9.0,0,300\n"
        "5.5,12.25,1,300\n"
        "6.25,14.0,0,100\n"
        "100.0,-50.0,1,200\n"
        "7.5,16.5,0,300\n"
        "8.25,18.0,1,400\n"
        "9.0,19.5,0,400\n"
        "10.0,21.0,1,400\n"
    ).encode("utf-8")

    b_csv, p_csv, l_csv = sl_u8(csv_text)
    raw_csv = record("dataset_from_csv", lib.bw_dataset_from_csv(ctx, p_csv, l_csv, 15, 44), skip_handle_prefix=True)
    ds = struct.unpack_from("<Q", raw_csv, 0)[0]

    record("dataset_col_stats_ddof0", lib.bw_dataset_col_stats(ctx, ds, 0))
    record("dataset_col_stats_ddof1", lib.bw_dataset_col_stats(ctx, ds, 1))
    record("dataset_get_col_0", lib.bw_dataset_get_col(ctx, ds, 0))
    record("dataset_extract_int_col_2", lib.bw_dataset_extract_int_col(ctx, ds, 2))
    record("dataset_extract_int_col_3", lib.bw_dataset_extract_int_col(ctx, ds, 3))
    record("dataset_col_summary_0", lib.bw_dataset_col_summary(ctx, ds, 0, 1, 7))
    record("dataset_correlate_0_1_ranks", lib.bw_dataset_correlate(ctx, ds, 0, 1, 1))

    # Mutate dataset: setCell, addRow, removeRow, then recompute
    record("dataset_set_cell", lib.bw_dataset_set_cell(ctx, ds, 7, 0, 25.0))
    add_v = np.array([11.5, 24.0, 0.0, 500.0], dtype=np.float64)
    record("dataset_add_row", lib.bw_dataset_add_row(ctx, ds, *sl_arr(add_v)))
    record("dataset_remove_row", lib.bw_dataset_remove_row(ctx, ds, 1))
    record("dataset_col_summary_after_mut", lib.bw_dataset_col_summary(ctx, ds, 0, 0, 5))
    record("dataset_correlate_after_mut", lib.bw_dataset_correlate(ctx, ds, 0, 1, 0))

    # All 4 CV strategies on resident dataset
    record("dataset_cv_kfold", lib.bw_dataset_cv(ctx, ds, 0, 2, 3, 3, 1, 42))
    record("dataset_cv_stratified", lib.bw_dataset_cv(ctx, ds, 1, 2, 3, 3, 1, 42))
    record("dataset_cv_group", lib.bw_dataset_cv(ctx, ds, 2, 2, 3, 3, 0, 0))
    record("dataset_cv_logo", lib.bw_dataset_cv(ctx, ds, 3, 2, 3, 0, 0, 0))

    # Free dataset
    assert lib.bw_dataset_free(ctx, ds) == 0

    # Matrix load with custom headers
    mat = np.array([1e15, 2.0, 1e15 + 1.0, 4.0, 1e15 + 3.0, 6.0], dtype=np.float64)
    b_hdr, p_hdr, l_hdr = sl_u8(b"offset\x00target")
    raw_mat = record(
        "dataset_from_matrix",
        lib.bw_dataset_from_matrix(ctx, *sl_arr(mat), 3, 2, p_hdr, l_hdr),
        skip_handle_prefix=True,
    )
    ds2 = struct.unpack_from("<Q", raw_mat, 0)[0]
    record("dataset_matrix_col_stats", lib.bw_dataset_col_stats(ctx, ds2, 1))
    assert lib.bw_dataset_free(ctx, ds2) == 0

    # Direct numerical & edge-case calls
    xs = np.array([-0.0, 0.0, 1e-100, 1.5, 1.5, 2.5, 100.0, -50.0, 3.25], dtype=np.float64)
    qs = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    record("describe_edge", lib.bw_describe(ctx, *sl_arr(xs), 1, *sl_arr(qs)))
    record("histogram_edge", lib.bw_histogram(ctx, *sl_arr(xs), 6))
    record("histogram_const", lib.bw_histogram(ctx, *sl_arr(np.array([7.0, 7.0, 7.0], dtype=np.float64)), 4))
    record("boxplot_edge", lib.bw_boxplot(ctx, *sl_arr(xs)))
    record("rankdata_edge", lib.bw_rankdata(ctx, *sl_arr(xs)))

    p_big = np.array([-1e100, 0.0, 1e100], dtype=np.float64)
    p_sml_x = np.array([-1e-100, 0.0, 1e-100], dtype=np.float64)
    p_sml_y = np.array([0.0, -1e-100, 1e-100], dtype=np.float64)
    record("pearsonr_overflow", lib.bw_pearsonr(ctx, *sl_arr(p_big), *sl_arr(p_big)))
    record("pearsonr_underflow", lib.bw_pearsonr(ctx, *sl_arr(p_sml_x), *sl_arr(p_sml_y)))
    record("spearmanr_ties", lib.bw_spearmanr(ctx, *sl_arr(xs), *sl_arr(xs[::-1].copy())))

    # Direct split_assign + cv_summary (including huge i64 group IDs > 2^53)
    labs = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=np.int64)
    grps = np.array([10, 10, 20, 20, 10, 30, 30, (1 << 60) + 7], dtype=np.int64)
    raw_sa = record("split_assign_strat", lib.bw_split_assign(ctx, 1, 8, *sl_arr(labs), 3, 1, 12345))
    fold_of = np.frombuffer(raw_sa, dtype=np.uint32, offset=8 + 3 * 8, count=8).copy()
    record("cv_summary_direct", lib.bw_cv_summary(ctx, *sl_arr(fold_of), 3, 3, *sl_arr(labs), *sl_arr(grps)))

    # Structured error parity checks
    b_syn, p_syn, l_syn = sl_u8(b'a\n"1"x\n')
    record("err_csv_syntax", lib.bw_dataset_from_csv(ctx, p_syn, l_syn, 15, 44))
    b_rag, p_rag, l_rag = sl_u8(b"a,b\n1,2\n3\n")
    record("err_csv_ragged", lib.bw_dataset_from_csv(ctx, p_rag, l_rag, 15, 44))
    b_cel, p_cel, l_cel = sl_u8(b"a,b\n1,2\n3,oops\n")
    record("err_csv_cell", lib.bw_dataset_from_csv(ctx, p_cel, l_cel, 15, 44))
    b_nan, p_nan, l_nan = sl_u8(b"a,b\n1,2\n3,NaN\n")
    record("err_csv_nonfinite", lib.bw_dataset_from_csv(ctx, p_nan, l_nan, 15, 44))
    record("err_limit_bins", lib.bw_histogram(ctx, *sl_arr(xs), 65537))

    assert lib.bw_ctx_free(ctx) == 0
    print(json.dumps(out))


if __name__ == "__main__":
    main()
