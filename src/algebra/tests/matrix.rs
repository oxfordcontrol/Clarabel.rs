#![allow(non_snake_case)]
use crate::algebra::*;

fn test_matrix_4x4_triu() -> CscMatrix<f64> {
    // A =
    //[ 4.0  -3.0   7.0    ⋅ ]
    //[  ⋅    8.0  -1.0    ⋅ ]
    //[  ⋅     ⋅    2.0  -3.0]
    //[  ⋅     ⋅     ⋅    1.0]
    let Ap = vec![0, 1, 3, 6, 8];
    let Ai = vec![0, 0, 1, 0, 1, 2, 2, 3];
    let Ax = vec![4., -3., 8., 7., -1., 2., -3., 1.];
    CscMatrix::new(4, 4, Ap, Ai, Ax)
}

fn test_matrix_4x4_tril() -> CscMatrix<f64> {
    let A = test_matrix_4x4_triu();
    A.t().into()
}

fn test_matrix_4x4() -> CscMatrix<f64> {
    // A =
    //[ 4.0  -3.0   7.0    ⋅ ]
    //[  ⋅    8.0  -1.0    ⋅ ]
    //[ 1.0    ⋅    2.0  -3.0]
    //[  ⋅   -1.0    ⋅    1.0]

    //NB: same as above, but with tril entries
    let Ap = vec![0, 2, 5, 8, 10];
    let Ai = vec![0, 2, 0, 1, 3, 0, 1, 2, 2, 3];
    let Ax = vec![4., 1., -3., 8., -1., 7., -1., 2., -3., 1.];
    CscMatrix::new(4, 4, Ap, Ai, Ax)
}

fn test_matrix_4x4_triu_2() -> CscMatrix<f64> {
    // A =
    //[ 4.0  -3.0   7.0    ⋅ ]
    //[  ⋅     ⋅   -1.0    ⋅ ]
    //[  ⋅     ⋅    2.0  -3.0]
    //[  ⋅     ⋅     ⋅    1.0]

    // NB: same as 4x4_triu, but with missing diagonal entry

    let Ap = vec![0, 1, 2, 5, 7];
    let Ai = vec![0, 0, 0, 1, 2, 2, 3];
    let Ax = vec![4., -3., 7., -1., 2., -3., 1.];
    CscMatrix::new(4, 4, Ap, Ai, Ax)
}

fn test_matrix_4x4_2() -> CscMatrix<f64> {
    // A =
    //[ 4.0  -3.0   7.0    ⋅ ]
    //[  ⋅    8.0  -1.0    ⋅ ]
    //[ 1.0    ⋅    2.0  -3.0]
    //[  ⋅   -1.0    ⋅    1.0]

    //NB: same as above, but with tril entries
    let Ap = vec![0, 2, 4, 7, 9];
    let Ai = vec![0, 2, 0, 3, 0, 1, 2, 2, 3];
    let Ax = vec![4., 1., -3., -1., 7., -1., 2., -3., 1.];
    CscMatrix::new(4, 4, Ap, Ai, Ax)
}

fn test_matrix_3x4() -> CscMatrix<f64> {
    // A =
    //[-1.0  -17.0  6.0  10.0]
    //[ 3.0     ⋅   7.0    ⋅ ]
    //[  ⋅    -4.0   ⋅   -5.0]
    let Ap = vec![0, 2, 4, 6, 8];
    let Ai = vec![0, 1, 0, 2, 0, 1, 0, 2];
    let Ax = vec![-1., 3., -17., -4., 6., 7., 10., -5.];
    CscMatrix::new(3, 4, Ap, Ai, Ax)
}

#[test]
fn test_nrows_ncols_nnz_is_square() {
    let A = test_matrix_3x4();
    let B = test_matrix_4x4_triu();
    assert_eq!(A.nrows(), 3);
    assert_eq!(A.ncols(), 4);
    assert_eq!(B.nrows(), 4);
    assert_eq!(B.ncols(), 4);
    assert!(!A.is_square());
    assert!(B.is_square());
    assert_eq!(A.nnz(), 8);
    assert_eq!(B.nnz(), 8);
}

#[test]
fn test_check_format() {
    assert!(test_matrix_3x4().check_format().is_ok());
    assert!(test_matrix_4x4().check_format().is_ok());
    assert!(test_matrix_4x4_triu().check_format().is_ok());
    assert!(test_matrix_4x4_2().check_format().is_ok());
    assert!(test_matrix_4x4_triu_2().check_format().is_ok());

    //bad col dimension
    let mut A = test_matrix_4x4();
    A.n = 10;
    assert!(A.check_format().is_err());

    //rowval / numeric value length mismatch (rowval too short)
    let mut A = test_matrix_4x4();
    A.rowval.pop();
    assert!(A.check_format().is_err());

    //rowval / numeric value length mismatch (nzval too short)
    let mut A = test_matrix_4x4();
    A.nzval.pop();
    assert!(A.check_format().is_err());

    //bad col ptr (end value wrong)
    let mut A = test_matrix_4x4();
    *A.colptr.last_mut().unwrap() = 100;
    assert!(A.check_format().is_err());

    //bad col ptr (first value wrong)
    let mut A = test_matrix_4x4();
    A.colptr[0] = 100;
    assert!(A.check_format().is_err());

    //bad col ptr (empty)
    let mut A = test_matrix_4x4();
    A.colptr = vec![];
    assert!(A.check_format().is_err());

    //badly ordered rows
    let mut A = test_matrix_4x4();
    //was Ai = vec![0, 2, 0, 1, 3, 0, 1, 2, 2, 3]
    A.rowval = vec![0, 2, 0, 3, 1, 0, 1, 2, 2, 3];
    assert!(A.check_format().is_err());

    //repeated matrix entry
    let mut A = test_matrix_4x4();
    //was Ai = vec![0, 2, 0, 1, 3, 0, 1, 2, 2, 3]
    A.rowval = vec![0, 2, 0, 1, 1, 0, 1, 2, 2, 3];
    assert!(A.check_format().is_err());

    //row index out of bounds
    let mut A = test_matrix_4x4();
    //was Ai = vec![0, 2, 0, 1, 3, 0, 1, 2, 2, 3]
    A.rowval = vec![0, 2, 0, 1, 4, 0, 1, 2, 2, 3];
    assert!(A.check_format().is_err());
}

#[test]
fn test_row_sums() {
    let A = test_matrix_3x4();
    let mut v = vec![0.0; 3];
    A.row_sums(&mut v);
    assert_eq!(v, vec![-2., 10., -9.]);
}

#[test]
fn test_col_sums() {
    let A = test_matrix_3x4();
    let mut v = vec![0.0; 4];
    A.col_sums(&mut v);
    assert_eq!(v, vec![2., -21., 13., 5.]);
}

#[test]
fn test_col_norms() {
    let A = test_matrix_3x4();
    let mut v = vec![0., -30., 12., 4.]; //big values should be ignored
    A.col_norms(&mut v);
    assert_eq!(v, vec![3., 17., 7., 10.]);

    let mut v = vec![0., -30., 12., 4.]; //big values should NOT be ignored
    A.col_norms_no_reset(&mut v);
    assert_eq!(v, vec![3., 17., 12., 10.]);
}

#[test]
fn test_col_norms_sym() {
    let A = test_matrix_4x4_triu();
    let mut v = vec![0., -30., 20., 4.]; //big values should be ignored
    A.col_norms_sym(&mut v);
    assert_eq!(v, vec![7., 8., 7., 3.]);

    let mut v = vec![0., -30., 12., 4.]; //big values should NOT be ignored
    A.col_norms_sym_no_reset(&mut v);
    assert_eq!(v, vec![7., 8., 12., 4.]);
}

#[test]
fn test_row_norms() {
    let A = test_matrix_3x4();
    let mut v = vec![0., -30., 12.]; //big values should be ignored
    A.row_norms(&mut v);
    assert_eq!(v, vec![17., 7., 5.]);

    let mut v = vec![0., -30., 12.]; //big values should NOT be ignored
    A.row_norms_no_reset(&mut v);
    assert_eq!(v, vec![17., 7., 12.]);
}

#[test]
fn test_scale() {
    let mut A = test_matrix_4x4_triu();
    A.scale(2.);
    let v = vec![8., -6., 16., 14., -2., 4., -6., 2.];
    assert_eq!(A.nzval, v);
}

#[test]
fn test_lrscaling() {
    // A =
    //[-1.0  -17.0  6.0  10.0]
    //[ 3.0     ⋅   7.0    ⋅ ]
    //[  ⋅    -4.0   ⋅   -5.0]
    let l = vec![2., -1., 3.];
    let r = vec![2., -1., 1., 4.];

    //lscale only
    let mut A = test_matrix_3x4();
    A.lscale(&l);
    assert_eq!(A.nzval, vec![-2., -3., -34., -12., 12., -7., 20., -15.]);

    //rscale only
    let mut A = test_matrix_3x4();
    A.rscale(&r);
    assert_eq!(A.nzval, vec![-2., 6., 17., 4., 6., 7., 40., -20.]);

    //both
    let mut A = test_matrix_3x4();
    A.lrscale(&l, &r);
    assert_eq!(A.nzval, vec![-4., -6., 34., 12., 12., -7., 80., -60.]);
}

#[test]
fn test_gemv() {
    let A = test_matrix_3x4();
    let x = vec![1., -2., 3., -4.];
    let mut y = vec![5., -6., 7.];
    let a = 2.;
    let b = -3.;

    A.gemv(&mut y, &x, a, b);
    assert_eq!(y, vec![7., 66., 35.]);

    let mut y = vec![1., -2., 3., -4.];
    let x = vec![5., -6., 7.];

    A.t().gemv(&mut y, &x, a, b);
    assert_eq!(y, vec![-49., -220., -33., 42.]);
}

#[test]
fn test_gemv_unrolled_lengths_and_scalars() {
    // Column lengths covering empty, < 4 fast path, exact 4-multiples, and all mod-4 remainders.
    let col_lens = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 17];
    let m = 20usize;
    let n = col_lens.len();

    let mut colptr = Vec::with_capacity(n + 1);
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    colptr.push(0);
    for (j, &len) in col_lens.iter().enumerate() {
        for r in 0..len {
            let row = (r + j) % m;
            rowval.push(row);
            // Exact integers so floating-point arithmetic has zero rounding error
            let v =
                ((j as i32 + 1) * (r as i32 + 2) * if (r + j) % 2 == 0 { 1 } else { -1 }) as f64;
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    let A = CscMatrix::new(m, n, colptr, rowval, nzval);

    let x_t: Vec<f64> = (0..m).map(|i| (i as i32 - 7) as f64).collect();
    let y0_t: Vec<f64> = (0..n).map(|j| ((j as i32) * 3 - 10) as f64).collect();
    let x_n: Vec<f64> = (0..n).map(|j| (j as i32 - 5) as f64).collect();
    let y0_n: Vec<f64> = (0..m).map(|i| ((i as i32) * 2 - 9) as f64).collect();

    let scalars = [
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (0.0, 2.5),
        (1.0, 0.0),
        (-1.0, 0.0),
        (2.5, 0.0),
        (1.0, 1.0),
        (-1.0, -1.0),
        (2.5, -3.5),
    ];

    for &(a, b) in &scalars {
        // Transpose: y = a * A^T * x + b * y
        let mut y = y0_t.clone();
        A.t().gemv(&mut y, &x_t, a, b);

        let mut expected_t = vec![0.0; n];
        for j in 0..n {
            let mut dot = 0.0;
            for k in A.colptr[j]..A.colptr[j + 1] {
                dot += A.nzval[k] * x_t[A.rowval[k]];
            }
            expected_t[j] = b * y0_t[j] + a * dot;
        }
        assert_eq!(y, expected_t, "A.t().gemv mismatch for a={a}, b={b}");

        // Non-transpose: y = a * A * x + b * y
        let mut yn = y0_n.clone();
        A.gemv(&mut yn, &x_n, a, b);

        let mut expected_n: Vec<f64> = y0_n.iter().map(|&v| b * v).collect();
        for j in 0..n {
            for k in A.colptr[j]..A.colptr[j + 1] {
                expected_n[A.rowval[k]] += a * A.nzval[k] * x_n[j];
            }
        }
        assert_eq!(yn, expected_n, "A.gemv mismatch for a={a}, b={b}");
    }

    // Verify f32 instantiation across unrolled + tail paths
    let A32 = CscMatrix::new(
        m,
        n,
        A.colptr.clone(),
        A.rowval.clone(),
        A.nzval.iter().map(|&v| v as f32).collect(),
    );
    let x32: Vec<f32> = x_t.iter().map(|&v| v as f32).collect();
    let mut y32: Vec<f32> = y0_t.iter().map(|&v| v as f32).collect();
    A32.t().gemv(&mut y32, &x32, -2.0f32, 3.0f32);
    for j in 0..n {
        let mut dot = 0.0f32;
        for k in A32.colptr[j]..A32.colptr[j + 1] {
            dot += A32.nzval[k] * x32[A32.rowval[k]];
        }
        assert_eq!(y32[j], 3.0f32 * (y0_t[j] as f32) - 2.0f32 * dot);
    }

    // Verify trailing elements of y when y.len() > A.n are still scaled by b
    let mut y_over = vec![4.0; n + 2];
    A.t().gemv(&mut y_over, &x_t, 1.0, 0.0);
    assert_eq!(y_over[n], 0.0);
    assert_eq!(y_over[n + 1], 0.0);

    let mut y_over2 = vec![4.0; n + 2];
    A.t().gemv(&mut y_over2, &x_t, 1.0, -2.0);
    assert_eq!(y_over2[n], -8.0);
    assert_eq!(y_over2[n + 1], -8.0);
}

#[test]
fn test_gemv_empty_matrix() {
    let A0 = CscMatrix::<f64>::zeros((0, 0));
    let mut y: Vec<f64> = vec![];
    A0.t().gemv(&mut y, &[], 1.0, 0.0);
    A0.gemv(&mut y, &[], 1.0, 0.0);

    let A_zero_cols = CscMatrix::<f64>::zeros((3, 0));
    let mut y_empty: Vec<f64> = vec![];
    A_zero_cols
        .t()
        .gemv(&mut y_empty, &[1.0, 2.0, 3.0], -1.0, 2.0);
    let mut y3 = vec![1.0, -2.0, 3.0];
    A_zero_cols.gemv(&mut y3, &[], -1.0, 2.0);
    assert_eq!(y3, vec![2.0, -4.0, 6.0]);
}

#[test]
#[should_panic]
fn test_gemv_t_panics_on_rowval_len_mismatch() {
    let mut A = test_matrix_3x4();
    A.rowval.push(0);
    let mut y = vec![0.0; 4];
    A.t().gemv(&mut y, &[1.0, 2.0, 3.0], 1.0, 0.0);
}

#[test]
#[should_panic]
fn test_gemv_n_panics_on_rowval_len_mismatch() {
    let mut A = test_matrix_3x4();
    A.rowval.push(0);
    let mut y = vec![0.0; 3];
    A.gemv(&mut y, &[1.0, 2.0, 3.0, 4.0], 1.0, 0.0);
}

#[test]
#[should_panic]
fn test_gemv_t_panics_on_oob_rowval() {
    let mut A = test_matrix_3x4();
    A.rowval[0] = 99;
    let mut y = vec![0.0; 4];
    A.t().gemv(&mut y, &[1.0, 2.0, 3.0], 1.0, 0.0);
}

#[test]
#[should_panic]
fn test_gemv_t_panics_on_non_monotone_colptr() {
    let mut A = test_matrix_3x4();
    A.colptr[1] = 5;
    A.colptr[2] = 3;
    let mut y = vec![0.0; 4];
    A.t().gemv(&mut y, &[1.0, 2.0, 3.0], 1.0, 0.0);
}

#[test]
fn test_symv() {
    let Aup = test_matrix_4x4_triu();
    let Alo = test_matrix_4x4_tril();
    let x = vec![1., 2., -3., -4.];
    let mut y = vec![0., 1., -1., 2.];
    let a = -2.;
    let b = 3.;

    let Asym = Aup.sym_up();
    Asym.symv(&mut y, &x, a, b);
    assert_eq!(y, vec![46.0, -29.0, -25.0, -4.0]);

    let mut y = vec![0., 1., -1., 2.];
    let Asym = Alo.sym_lo();
    Asym.symv(&mut y, &x, a, b);
    assert_eq!(y, vec![46.0, -29.0, -25.0, -4.0]);
}

#[test]
fn test_quad_form() {
    let Aup = test_matrix_4x4_triu();
    let Alo = test_matrix_4x4_tril();

    let x = vec![1., 2., -3., -4.];
    let y = vec![0., 1., -1., 2.];

    let val1 = Aup.sym_up().quad_form(&y, &x);
    let val2 = Aup.sym(MatrixTriangle::Triu).quad_form(&y, &x);
    assert_eq!(val1, 15.);
    assert_eq!(val2, 15.);

    let val1 = Alo.sym_lo().quad_form(&y, &x);
    let val2 = Alo.sym(MatrixTriangle::Tril).quad_form(&y, &x);
    assert_eq!(val1, 15.);
    assert_eq!(val2, 15.);
}

#[test]
fn test_matrix_to_triu() {
    let Afull = test_matrix_4x4();
    let Atriu = test_matrix_4x4_triu();

    let B = Afull.to_triu();
    assert_eq!(B, Atriu);
}

#[test]
fn test_matrix_to_triu_missing_diag() {
    let Afull = test_matrix_4x4_2();
    let Atriu = test_matrix_4x4_triu_2();
    let B = Afull.to_triu();
    assert_eq!(B, Atriu);
}

#[test]
fn test_matrix_to_triu_identity() {
    let A = CscMatrix::<f64>::identity(4);
    let B = A.to_triu();
    assert_eq!(B, A);
}

#[test]
fn test_matrix_to_triu_empty() {
    let A = CscMatrix::<f64>::zeros((5, 5));
    let B = A.to_triu();
    assert_eq!(B, A);
}

#[test]
#[should_panic]
fn test_matrix_to_triu_notsquare() {
    let A = CscMatrix::<f64>::zeros((5, 4));
    let B = A.to_triu();
    assert_eq!(B, A);
}

#[test]
fn test_matrix_select_rows() {
    let A = test_matrix_4x4();

    // reduce by one row
    let rowidx = vec![true, true, false, true];
    let Ared = A.select_rows(&rowidx);

    assert_eq!(Ared.ncols(), 4);
    assert_eq!(Ared.nrows(), 3);
    assert_eq!(Ared.colptr, vec![0, 1, 4, 6, 7]);
    assert_eq!(Ared.rowval, vec![0, 0, 1, 2, 0, 1, 2]);
    assert_eq!(Ared.nzval, vec![4.0, -3.0, 8.0, -1.0, 7.0, -1.0, 1.0]);

    // reduce by three rows
    let rowidx = vec![false, false, false, true];
    let Ared = A.select_rows(&rowidx);

    assert_eq!(Ared.ncols(), 4);
    assert_eq!(Ared.nrows(), 1);
    assert_eq!(Ared.colptr, vec![0, 0, 1, 1, 2]);
    assert_eq!(Ared.rowval, vec![0, 0]);
    assert_eq!(Ared.nzval, vec![-1.0, 1.0]);

    // reduce all rows
    let rowidx = vec![false; 4];
    let Ared = A.select_rows(&rowidx);

    assert_eq!(Ared.ncols(), 4);
    assert_eq!(Ared.nrows(), 0);
    assert_eq!(Ared.colptr, vec![0, 0, 0, 0, 0]);
    assert_eq!(Ared.rowval, Vec::<usize>::new());
    assert_eq!(Ared.nzval, Vec::<f64>::new());
}
