#![allow(non_snake_case)]

use clarabel::io::ConfigurablePrintTarget;
use clarabel::solver::traits::ProblemData;
use clarabel::{algebra::*, solver::*};
use clarabel::{default_infinity, get_infinity, set_infinity};

#[allow(clippy::type_complexity)]
fn presolve_test_data() -> (
    CscMatrix<f64>,
    Vec<f64>,
    CscMatrix<f64>,
    Vec<f64>,
    Vec<SupportedConeT<f64>>,
) {
    let n = 3;
    let P = CscMatrix::identity(n);
    let mut A2 = CscMatrix::identity(n);
    A2.negate();
    let mut A = CscMatrix::vcat(&P, &A2).unwrap();
    A.scale(2.);

    let c = vec![3., -2., 1.];
    let b = vec![1.; 2 * n];

    let cones = vec![NonnegativeConeT(3), NonnegativeConeT(3)];

    (P, c, A, b, cones)
}

#[test]
fn test_presolve_single_unbounded() {
    let (P, c, A, mut b, cones) = presolve_test_data();

    b[3] = 1e30_f64;

    let settings = DefaultSettings::default();

    let mut solver = DefaultSolver::new(&P, &c, &A, &b, &cones, settings).unwrap();

    solver.solve();

    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert_eq!(solver.variables.z.len(), 5);
    assert_eq!(solver.solution.z[3], 0.);
    assert_eq!(solver.solution.s[3], get_infinity());
}

#[test]
fn test_presolve_single_unbounded_2() {
    // tests against https://github.com/oxfordcontrol/Clarabel.rs/issues/127
    let (P, c, A, mut b, _) = presolve_test_data();

    b[4] = 1e30_f64;

    let cones = vec![ZeroConeT(2), NonnegativeConeT(4)];

    let settings = DefaultSettings::default();

    let mut solver = DefaultSolver::new(&P, &c, &A, &b, &cones, settings).unwrap();

    solver.solve();

    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert_eq!(solver.variables.z.len(), 5);
}

#[test]
fn test_presolve_completely_redundant_cone() {
    let (P, c, A, mut b, cones) = presolve_test_data();

    b[0] = 1e30_f64;
    b[1] = 1e30_f64;
    b[2] = 1e30_f64;

    let settings = DefaultSettings::default();

    let mut solver = DefaultSolver::new(&P, &c, &A, &b, &cones, settings).unwrap();

    solver.solve();

    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert_eq!(solver.variables.z.len(), 3);
    assert_eq!(solver.solution.z[0..3], vec![0., 0., 0.]);
    let inf = get_infinity();
    assert_eq!(solver.solution.s[0..3], vec![inf, inf, inf]);
    let refsol = vec![-0.5, 2., -0.5];
    assert!(solver.solution.x.dist(&refsol) <= 1e-6);
}

#[test]
fn test_presolve_every_constraint_redundant() {
    let (P, mut c, A, mut b, cones) = presolve_test_data();

    b.fill(1e30_f64);

    let settings = DefaultSettings::default();

    let mut solver = DefaultSolver::new(&P, &c, &A, &b, &cones, settings).unwrap();

    solver.solve();

    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert_eq!(solver.variables.z.len(), 0);
    assert!(solver.solution.x.dist(c.negate()) <= 1e-6);
}

#[test]
fn test_presolve_settable_bound() {
    default_infinity();
    let default_bound = get_infinity();
    set_infinity(1e21_f64);
    assert_eq!(get_infinity(), 1e21_f64);
    default_infinity();
    assert_eq!(get_infinity(), default_bound);
}

fn cone_numel<T: FloatT>(cone: &SupportedConeT<T>) -> usize {
    match cone {
        SupportedConeT::ZeroConeT(d)
        | SupportedConeT::NonnegativeConeT(d)
        | SupportedConeT::SecondOrderConeT(d) => *d,
        SupportedConeT::ExponentialConeT() | SupportedConeT::PowerConeT(_) => 3,
        SupportedConeT::GenPowerConeT(a, d2) => a.len() + *d2,
        #[cfg(feature = "sdp")]
        SupportedConeT::PSDTriangleConeT(d) => d * (d + 1) / 2,
    }
}

fn assert_valid_farkas_certificate<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT<T>],
    solver: &DefaultSolver<T>,
) {
    let sol = &solver.solution;
    assert_eq!(sol.status, SolverStatus::PrimalInfeasible);
    assert_eq!(sol.iterations, 0);
    assert!(sol.obj_val.is_nan());
    assert!(sol.obj_val_dual.is_nan());
    assert!(sol.r_prim.is_nan());
    assert!(sol.r_dual.is_nan());
    assert_eq!(sol.x.len(), A.n);
    assert_eq!(sol.s.len(), A.m);
    assert_eq!(sol.z.len(), A.m);
    assert!(sol.x.iter().all(|&v| v == T::zero()));
    assert!(sol.s.iter().all(|&v| v == T::zero()));
    assert!(sol.z.iter().all(|&v| v.is_finite()));

    // Check dual cone membership
    let mut idx = 0;
    for cone in cones {
        let numel = cone_numel(cone);
        match cone {
            SupportedConeT::ZeroConeT(_) => {}
            SupportedConeT::NonnegativeConeT(_) | SupportedConeT::SecondOrderConeT(1) => {
                for &zi in &sol.z[idx..idx + numel] {
                    assert!(zi >= T::zero(), "expected nonnegative dual >= 0");
                }
            }
            #[cfg(feature = "sdp")]
            SupportedConeT::PSDTriangleConeT(1) => {
                for &zi in &sol.z[idx..idx + numel] {
                    assert!(zi >= T::zero(), "expected 1D PSD dual >= 0");
                }
            }
            _ => {
                for &zi in &sol.z[idx..idx + numel] {
                    assert_eq!(zi, T::zero(), "expected non-linear cone dual == 0");
                }
            }
        }
        idx += numel;
    }

    // Check b^T z == -1 (skipping zero z entries so +inf b entries in dropped rows do not yield NaN)
    let mut bz = T::zero();
    for (&bi, &zi) in b.iter().zip(sol.z.iter()) {
        if zi != T::zero() {
            bz += bi * zi;
        }
    }
    let bz_tol = T::max(
        T::from(1e-6).unwrap(),
        T::epsilon() * T::from(1000.0).unwrap(),
    );
    assert!(
        (bz + T::one()).abs() <= bz_tol,
        "expected b^T z == -1, got {bz:?}"
    );

    let mut residual = vec![T::zero(); A.n];
    for (col, acc) in residual.iter_mut().enumerate() {
        for k in A.colptr[col]..A.colptr[col + 1] {
            let zr = sol.z[A.rowval[k]];
            if zr != T::zero() {
                *acc += A.nzval[k] * zr;
            }
        }
    }
    let rel_res = residual.norm() / T::max(T::one(), sol.z.norm());
    assert!(rel_res < -bz * solver.settings().tol_infeas_rel);
    assert_eq!(solver.info.res_primal_inf, rel_res);
}

#[test]
fn test_presolve_infeasible_empty_rows() {
    let P = CscMatrix::identity(2);
    let q = vec![0.0, 0.0];

    // 1. Nonnegative empty row with b < 0, plus explicit structural zero in A
    let A = CscMatrix::new(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![0.0, 1.0], // row 0 has an explicit structural zero -> effectively empty
    );
    let b = vec![-2.5, 1.0];
    let cones = vec![NonnegativeConeT(2)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);

    // 2. ZeroCone empty row with positive b
    let b_pos = vec![3.0, 1.0];
    let cones_eq = vec![ZeroConeT(1), NonnegativeConeT(1)];
    let mut solver = DefaultSolver::new(&P, &q, &A, &b_pos, &cones_eq, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b_pos, &cones_eq, &solver);

    // 3. ZeroCone empty row with negative b and dropped +inf Nonneg row
    let A_inf = CscMatrix::new(3, 2, vec![0, 1, 2], vec![0, 2], vec![0.0, 1.0]);
    let b_inf = vec![-4.0, f64::INFINITY, 1.0];
    let cones_inf = vec![ZeroConeT(1), NonnegativeConeT(2)];
    let mut solver = DefaultSolver::new(&P, &q, &A_inf, &b_inf, &cones_inf, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A_inf, &b_inf, &cones_inf, &solver);
    assert_eq!(solver.solution.z[1], 0.0);
}

#[test]
fn test_presolve_infeasible_singleton_bounds() {
    let P = CscMatrix::identity(2);
    let q = vec![1.0, -1.0];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    // 1. NN + NN: x_0 <= 1.0 and -x_0 <= -2.0 (2 <= x_0 <= 1)
    let A = CscMatrix::from(&[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]);
    let b = vec![1.0, -2.0, 5.0];
    let cones = vec![NonnegativeConeT(3)];
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);

    // 2. Zero + NN (positive a on Zero): 2*x_0 == 6.0 (x_0 == 3) and x_0 <= 2.0
    let A = CscMatrix::from(&[[2.0, 0.0], [1.0, 0.0], [0.0, -1.0]]);
    let b = vec![6.0, 2.0, 0.0];
    let cones = vec![ZeroConeT(1), NonnegativeConeT(2)];
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);

    // 3. Zero + NN (negative a on Zero): -3*x_0 == -3.0 (x_0 == 1) and -x_0 <= -2.0 (x_0 >= 2)
    let A = CscMatrix::from(&[[-3.0, 0.0], [-1.0, 0.0]]);
    let b = vec![-3.0, -2.0];
    let cones = vec![ZeroConeT(1), NonnegativeConeT(1)];
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);

    // 4. Zero + Zero: x_0 == 1.0 and 2*x_0 == 5.0
    let A = CscMatrix::from(&[[1.0, 0.0], [2.0, 0.0]]);
    let b = vec![1.0, 5.0];
    let cones = vec![ZeroConeT(2)];
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
}

#[test]
fn test_presolve_infeasible_row_activity() {
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    // 1. ZeroCone upper-activity violation: sum(w) == 1.0 with 0 <= w_i <= 0.1 (n = 5 -> max sum = 0.5 < 1.0)
    let n = 5;
    let P = CscMatrix::identity(n);
    let q = vec![0.0; n];
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(1 + 2 * n);
    rows.push(vec![1.0; n]);
    for i in 0..n {
        let mut r = vec![0.0; n];
        r[i] = 1.0;
        rows.push(r);
    }
    for i in 0..n {
        let mut r = vec![0.0; n];
        r[i] = -1.0;
        rows.push(r);
    }
    let A = CscMatrix::from(&rows);
    let mut b = vec![1.0];
    b.extend(vec![0.1; n]);
    b.extend(vec![0.0; n]);
    let cones = vec![ZeroConeT(1), NonnegativeConeT(2 * n)];
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);

    // 2. NonnegativeCone lower-activity violation with mixed signs:
    //    2*x_0 - 3*x_1 <= 0.0  with x_0 >= 2.0 and x_1 <= 1.0 (min_act = 4 - 3 = 1 > 0)
    let P2 = CscMatrix::identity(2);
    let q2 = vec![0.0, 0.0];
    let A2 = CscMatrix::from(&[[2.0, -3.0], [-1.0, 0.0], [0.0, 1.0]]);
    let b2 = vec![0.0, -2.0, 1.0];
    let cones2 = vec![NonnegativeConeT(3)];
    let mut solver = DefaultSolver::new(&P2, &q2, &A2, &b2, &cones2, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A2, &b2, &cones2, &solver);

    // 3. ZeroCone lower-activity violation with mixed signs:
    //    2*x_0 - 3*x_1 == 0.0 with x_0 >= 2.0 and x_1 <= 1.0 (min_act = 1 > 0)
    let cones3 = vec![ZeroConeT(1), NonnegativeConeT(2)];
    let mut solver = DefaultSolver::new(&P2, &q2, &A2, &b2, &cones3, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A2, &b2, &cones3, &solver);
}

#[test]
fn test_presolve_infeasible_mixed_cones() {
    let P = CscMatrix::identity(3);
    let q = vec![1.0, 1.0, 1.0];
    // Rows:
    //   0: ZeroCone      x_0 + x_1 == 5.0
    //   1..4: SOC(3)     [x_0, x_1, x_2] + s_soc == [1, 0, 0]
    //   4..6: Nonneg(2)  x_0 <= 1.0, x_1 <= 1.0
    let A = CscMatrix::from(&[
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]);
    let b = vec![5.0, 1.0, 0.0, 0.0, 1.0, 1.0];
    let cones = vec![ZeroConeT(1), SecondOrderConeT(3), NonnegativeConeT(2)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
    assert_eq!(&solver.solution.z[1..4], &[0.0, 0.0, 0.0]);

    // Verify calling solve() a second time is idempotent
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
}

#[cfg(feature = "sdp")]
#[test]
fn test_presolve_infeasible_mixed_with_psd() {
    let P = CscMatrix::identity(2);
    let q = vec![0.0, 0.0];
    // Rows:
    //   0..3: PSDTriangleConeT(2) (3 entries)
    //   3..5: NonnegativeConeT(2) x_0 <= 1.0, -x_0 <= -3.0
    let A = CscMatrix::from(&[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]);
    let b = vec![1.0, 0.0, 1.0, 1.0, -3.0];
    let cones = vec![PSDTriangleConeT(2), NonnegativeConeT(2)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
    assert_eq!(&solver.solution.z[0..3], &[0.0, 0.0, 0.0]);
}

#[test]
fn test_presolve_euclidean_residual() {
    let P = CscMatrix::identity(4);
    let mut A = CscMatrix::from(&[
        [1., 1., 1., 1.],
        [-49., 0., 0., 0.],
        [0., -49., 0., 0.],
        [0., 0., -49., 0.],
        [0., 0., 0., -49.],
    ]);
    A.scale(2.0_f64.powi(26));
    let b = [-1., 0., 0., 0., 0.];
    let cones = [NonnegativeConeT(5)];
    let mut settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();
    // Each residual is below 1e-8, but together they exceed the IPM tolerance.
    let solver = DefaultSolver::new(&P, &[0.; 4], &A, &b, &cones, settings.clone()).unwrap();
    assert!(!solver.data.is_presolve_infeasible());

    settings.tol_infeas_rel = 2e-8;
    let mut solver = DefaultSolver::new(&P, &[0.; 4], &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
    assert!(solver.info.res_primal_inf > 1e-8);
}

#[test]
fn test_presolve_safety_fallbacks() {
    let P = CscMatrix::identity(2);
    let q = vec![0.0, 0.0];

    // 1. presolve_enable = false must bypass presolve and run IPM
    let A = CscMatrix::from(&[[1.0, 0.0], [-1.0, 0.0]]);
    let b = vec![1.0, -2.0];
    let cones = vec![NonnegativeConeT(2)];
    let settings_off = DefaultSettingsBuilder::default()
        .verbose(false)
        .presolve_enable(false)
        .build()
        .unwrap();
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings_off).unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::PrimalInfeasible);
    assert!(solver.solution.iterations > 0);

    // 2. Near-feasible bounds within tol_feas must fall back to IPM and solve
    let b_near = vec![1.0, -(1.0 + 1e-10)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();
    let mut solver = DefaultSolver::new(&P, &q, &A, &b_near, &cones, settings.clone()).unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);

    // 3. Verification rejection (impossibly strict tol_infeas_rel with 1-ULP inexact reciprocal,
    //    since 49.0_f64 * (1.0_f64 / 49.0_f64) != 1.0_f64) must fall back cleanly to IPM.
    let A_inexact = CscMatrix::from(&[[49.0, 0.0], [-41.0, 0.0]]);
    let b_inexact = vec![49.0, -82.0]; // x_0 <= 1.0 and x_0 >= 2.0
    let settings_strict = DefaultSettingsBuilder::default()
        .verbose(false)
        .tol_infeas_rel(1e-20)
        .build()
        .unwrap();
    let mut solver =
        DefaultSolver::new(&P, &q, &A_inexact, &b_inexact, &cones, settings_strict).unwrap();
    solver.solve();
    assert!(matches!(
        solver.solution.status,
        SolverStatus::PrimalInfeasible | SolverStatus::AlmostPrimalInfeasible
    ));
    assert!(solver.solution.iterations > 0);

    // 4. Feasible problem with catastrophic cancellation in naive row-activity sum
    //    Feasible at (1e16, -0.3, 1e16), but CSC order loses -0.3 before
    //    the two large terms cancel. The verifier must reject that candidate.
    let P3 = CscMatrix::identity(3);
    let q3 = vec![0.0; 3];
    let A3 = CscMatrix::from(&[
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, -1.0],
    ]);
    let b3 = vec![-1e16, 0.3, 1e16, -0.3];
    let cones3 = vec![NonnegativeConeT(4)];
    let x = [-b3[0], -b3[1], b3[2]];
    let activity = (0..3).fold(0., |sum, j| sum + A3.get_entry((3, j)).unwrap() * x[j]);
    assert!(activity > b3[3] + settings.tol_feas);
    let solver3 = DefaultSolver::new(&P3, &q3, &A3, &b3, &cones3, settings).unwrap();
    assert!(!solver3.data.is_presolve_infeasible());
}

#[test]
fn test_presolve_updated_tolerances_match_fresh_solver() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    let P = CscMatrix::identity(1);
    let A = CscMatrix::from(&[[49.], [-41.]]);
    let b = [49., -82.];
    let cones = [NonnegativeConeT(2)];
    let make_solver = |settings| DefaultSolver::new(&P, &[0.], &A, &b, &cones, settings).unwrap();
    for (feas, abs, rel) in [(1e-8, 1e-8, 1e-20), (1., 1e-8, 1e-8), (1e-8, 2., 1e-8)] {
        let mut solver = make_solver(DefaultSettings::default());
        solver.print_to_buffer();
        solver.solve();
        assert_valid_farkas_certificate(&A, &b, &cones, &solver);

        let called = Arc::new(AtomicBool::new(false));
        let flag = called.clone();
        solver.set_termination_callback(move |_| {
            flag.store(true, Ordering::Relaxed);
            false
        });
        let mut settings = solver.settings().clone();
        settings.tol_feas = feas;
        settings.tol_infeas_abs = abs;
        settings.tol_infeas_rel = rel;
        let mut fresh = make_solver(settings.clone());
        fresh.print_to_sink();
        fresh.solve();
        assert!(fresh.solution.iterations > 0);
        solver.update_settings(settings).unwrap();
        solver.solve();
        assert_eq!(solver.solution.iterations, fresh.solution.iterations);
        assert_eq!(solver.solution.status, fresh.solution.status);
        assert_eq!(solver.info.res_primal_inf, fresh.info.res_primal_inf);
        assert!(called.load(Ordering::Relaxed));
        assert_eq!(
            solver
                .get_print_buffer()
                .unwrap()
                .matches("Terminated with status")
                .count(),
            2
        );
    }
}

#[test]
fn test_presolve_rebuild_preserves_large_rhs() {
    let P = CscMatrix::identity(1);
    let A = CscMatrix::from(&[[0.], [49.], [-41.]]);
    let b = [1e30, 49., -82.];
    let cones = [ZeroConeT(1), NonnegativeConeT(2)];
    let mut settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();
    let mut solver = DefaultSolver::new(&P, &[0.], &A, &b, &cones, settings.clone()).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
    assert_eq!(solver.solution.z[0], 0.);

    // A finite RHS above the infinity threshold must still be excluded
    // from certification when setup is repeated.
    settings.tol_infeas_rel = 1e-20;
    solver.update_settings(settings).unwrap();
    assert!(!solver.data.is_presolve_infeasible());
}

#[test]
fn test_presolve_data_updating_non_regression() {
    let (P, c, A, b, cones) = presolve_test_data();
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .presolve_enable(true)
        .build()
        .unwrap();

    // Feasible problem with finite bounds must keep data_updating enabled
    let mut solver = DefaultSolver::new(&P, &c, &A, &b, &cones, settings.clone()).unwrap();
    assert!(solver.is_data_update_allowed());
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);

    let b_updated = vec![2.0; b.len()];
    solver.update_b(&b_updated).unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
}

#[test]
fn test_presolve_infeasible_data_updates_match_ipm() {
    let (P, c, A, mut b, cones) = presolve_test_data();
    b[0] = -1.0;
    b[3] = -1.0; // 2*x_0 <= -1 and -2*x_0 <= -1

    type Update = fn(&mut DefaultSolver) -> Result<(), DataUpdateError>;
    let updates: [Update; 5] = [
        |s| s.update_P(&vec![3.0; 3]),
        |s| s.update_q(&vec![1.0; 3]),
        |s| s.update_A(&(vec![0], vec![-4.0])),
        |s| s.update_b(&vec![2.0; 6]),
        |s| s.update_data(&[], &vec![1.0; 3], &[], &vec![2.0; 6]),
    ];
    for (i, update) in updates.iter().enumerate() {
        let make_solver = |presolve| {
            let settings = DefaultSettingsBuilder::default()
                .verbose(false)
                .presolve_enable(presolve)
                .build()
                .unwrap();
            DefaultSolver::new(&P, &c, &A, &b, &cones, settings).unwrap()
        };
        let mut solver = make_solver(true);
        solver.solve();
        assert_valid_farkas_certificate(&A, &b, &cones, &solver);
        let z = solver.solution.z.clone();

        assert!(solver.is_data_update_allowed());
        update(&mut solver).unwrap();
        assert!(!solver.data.is_presolve_infeasible());
        assert!(solver.is_data_update_allowed());
        assert!(solver.settings().presolve_enable);
        // the previous result stays available until the next solve
        assert_eq!(solver.solution.status, SolverStatus::PrimalInfeasible);
        assert_eq!(solver.info.status, SolverStatus::PrimalInfeasible);
        assert_eq!(solver.solution.z, z);
        solver.solve();

        let mut reference = make_solver(false);
        update(&mut reference).unwrap();
        reference.solve();
        assert_eq!(solver.solution.status, reference.solution.status);
        assert_eq!(solver.solution.iterations, reference.solution.iterations);
        assert_eq!(solver.solution.x, reference.solution.x);
        assert_eq!(solver.solution.z, reference.solution.z);
        if i >= 3 {
            assert_eq!(solver.solution.status, SolverStatus::Solved);
        }
    }
}

#[test]
fn test_presolve_infeasible_data_update_errors() {
    let P = CscMatrix::identity(1);
    let cones = [NonnegativeConeT(3)];
    let mut settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    // row 0 has an infinite bound, so an ordinary solver would remove it
    let A = CscMatrix::from(&[[1.0], [1.0], [-1.0]]);
    let b = [f64::INFINITY, 1.0, -2.0];
    let mut solver = DefaultSolver::new(&P, &[0.], &A, &b, &cones, settings.clone()).unwrap();
    assert!(!solver.is_data_update_allowed());
    assert!(matches!(
        solver.update_b(&vec![1.0; 3]),
        Err(DataUpdateError::PresolveIsActive)
    ));
    assert!(solver.data.is_presolve_infeasible());

    // row 0 is a structural zero that an ordinary solver would drop
    let A = CscMatrix::new(3, 1, vec![0, 3], vec![0, 1, 2], vec![0.0, 1.0, -1.0]);
    let b = [1.0, 1.0, -2.0];
    settings.input_sparse_dropzeros = true;
    let mut solver = DefaultSolver::new(&P, &[0.], &A, &b, &cones, settings.clone()).unwrap();
    assert!(!solver.is_data_update_allowed());
    assert!(matches!(
        solver.update_b(&vec![1.0; 3]),
        Err(DataUpdateError::DroppedStructuralZeros)
    ));
    assert!(solver.data.is_presolve_infeasible());

    // a malformed update must leave a solver that can still be used
    settings.input_sparse_dropzeros = false;
    let mut solver = DefaultSolver::new(&P, &[0.], &A, &b, &cones, settings).unwrap();
    assert!(matches!(
        solver.update_b(&vec![1.0; 2]),
        Err(DataUpdateError::BadFormat(_))
    ));
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::PrimalInfeasible);
}

#[cfg(feature = "sdp")]
#[test]
fn test_presolve_infeasible_data_update_chordal() {
    // diagonal 4x4 PSD block, which chordal decomposition would split
    let P = CscMatrix::identity(1);
    let mut rows = vec![[0.0]; 10];
    let mut b = vec![0.0; 10];
    for i in [0, 2, 5, 9] {
        rows[i][0] = -1.0;
        b[i] = 1.0;
    }
    rows.extend([[1.0], [-1.0]]);
    b.extend([1.0, -2.0]);
    let A = CscMatrix::from(&rows);
    let cones = [PSDTriangleConeT(4), NonnegativeConeT(2)];
    for chordal in [true, false] {
        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .chordal_decomposition_enable(chordal)
            .build()
            .unwrap();
        let mut solver = DefaultSolver::new(&P, &[0.], &A, &b, &cones, settings).unwrap();
        assert!(solver.data.is_presolve_infeasible());
        assert_eq!(solver.is_data_update_allowed(), !chordal);
        let result = solver.update_q(&vec![1.0]);
        if chordal {
            assert!(matches!(
                result,
                Err(DataUpdateError::ChordalDecompositionIsActive)
            ));
        } else {
            result.unwrap();
        }
    }
}

// Each problem is infeasible in exact arithmetic, but by less than the IPM's
// relative primal tolerance, so presolve must not override a `Solved` result.
#[test]
fn test_presolve_defers_to_ipm_tolerance() {
    let solve =
        |P: CscMatrix<f64>, A: &CscMatrix<f64>, b: &[f64], cones: &[SupportedConeT<f64>]| {
            let settings = DefaultSettingsBuilder::default()
                .verbose(false)
                .build()
                .unwrap();
            let mut solver =
                DefaultSolver::new(&P, &vec![0.0; A.n], A, b, cones, settings).unwrap();
            solver.solve();
            assert_eq!(solver.solution.status, SolverStatus::Solved);
        };

    // sum(w) == 1 with w >= 0 and equal caps rounded to single precision
    let n = 49;
    let caps = CscMatrix::identity(n);
    let mut floors = CscMatrix::identity(n);
    floors.negate();
    let A = CscMatrix::vcat(&CscMatrix::from(&[vec![1.0; n]]), &caps).unwrap();
    let A = CscMatrix::vcat(&A, &floors).unwrap();
    let mut b = vec![1.0];
    b.extend(vec![(1.0_f32 / n as f32) as f64; n]);
    b.extend(vec![0.0; n]);
    assert!(b[1] * (n as f64) < 1.0 - 1e-8);
    solve(
        CscMatrix::identity(n),
        &A,
        &b,
        &[ZeroConeT(1), NonnegativeConeT(2 * n)],
    );

    // x_0 <= 1 and x_0 >= 1 + 1e-6, with x_1 >= 1e4 making ||b|| large, or
    // written as 1e-4 * x_1 >= 1 so that only ||x|| is large
    for (a, b) in [(-1.0, -1e4), (-1e-4, -1.0)] {
        let A = CscMatrix::from(&[[1.0, 0.0], [-1.0, 0.0], [0.0, a]]);
        solve(
            CscMatrix::identity(2),
            &A,
            &[1.0, -1.0 - 1e-6, b],
            &[NonnegativeConeT(3)],
        );
    }

    // The same conflict beside constraints that add little to ||x||: one large
    // bound, or many unit boxes whose slacks are large only in aggregate
    let A = CscMatrix::from(&[[1.0, 0.0], [-1.0, 0.0], [1.0, 1.0]]);
    solve(
        CscMatrix::zeros((2, 2)),
        &A,
        &[1.0, -1.0 - 3e-8, 1e2],
        &[NonnegativeConeT(3)],
    );

    let n = 200;
    let upper = CscMatrix::identity(n);
    let mut lower = CscMatrix::identity(n);
    lower.negate();
    let mut b = vec![1.0; 2 * n];
    b[n] = -1.0 - 3e-8;
    let A = CscMatrix::vcat(&upper, &lower).unwrap();
    solve(CscMatrix::zeros((n, n)), &A, &b, &[NonnegativeConeT(2 * n)]);
}

#[test]
fn test_presolve_rejects_inaccurate_f32_normalization() {
    let P = CscMatrix::identity(1);
    let A = CscMatrix::from(&[[3.0_f32 / 16.], [-1. / 16.]]);
    let b = [3. / 16., -1.00002 / 16.];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();
    let mut solver =
        DefaultSolver::new(&P, &[0.], &A, &b, &[NonnegativeConeT(2)], settings).unwrap();
    // Rescaling the candidate in f32 gives b'z = -0.99609375.
    assert!(!solver.data.is_presolve_infeasible());
    solver.solve();
    assert!(solver.solution.iterations > 0);
}

#[test]
fn test_presolve_infeasible_f32() {
    let P: CscMatrix<f32> = CscMatrix::identity(2);
    let q: Vec<f32> = vec![0.0, 0.0];
    let A: CscMatrix<f32> = CscMatrix::from(&[[1.0_f32, 1.0], [1.0, 0.0], [0.0, 1.0]]);
    let b: Vec<f32> = vec![5.0, 1.0, 1.0];
    let cones: Vec<SupportedConeT<f32>> = vec![ZeroConeT(1), NonnegativeConeT(2)];
    let settings = DefaultSettingsBuilder::<f32>::default()
        .verbose(false)
        .tol_infeas_abs(1e-5_f32)
        .tol_infeas_rel(1e-5_f32)
        .tol_feas(1e-5_f32)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::<f32>::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
}

#[test]
fn test_presolve_infeasible_verbose_output() {
    let P = CscMatrix::identity(2);
    let q = vec![0.0, 0.0];
    let A = CscMatrix::from(&[[1.0, 0.0], [-1.0, 0.0]]);
    let b = vec![1.0, -2.0];
    let cones = vec![NonnegativeConeT(2)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(true)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.print_to_buffer();
    solver.solve();

    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
    let output = solver.get_print_buffer().unwrap();
    assert!(output.contains("presolve: problem proven primal infeasible"));
    assert!(output.contains("Terminated with status = PrimalInfeasible"));
    assert!(output.contains("variables     = 2"));
    assert!(output.contains("constraints   = 2"));
    assert!(output.contains("Nonnegative = 1,  numel = 2"));
    assert!(output.contains("linear algebra: not initialized"));
    assert!(output.contains("max iter = "));
    assert!(!output.contains("indirect / ,"));
}

#[test]
fn test_presolve_infeasible_collapsed_soc1() {
    let P = CscMatrix::identity(1);
    let q = [0.0];
    // SecondOrderConeT(1) collapses to NonnegativeConeT(1): x_0 <= 1.0 and -x_0 <= -2.0.
    let A = CscMatrix::from(&[[1.0], [-1.0]]);
    let b = [1.0, -2.0];
    let cones = [SecondOrderConeT(1), NonnegativeConeT(1)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
}

#[test]
fn test_presolve_update_settings_keeps_certification_and_non_tol_noop() {
    let P = CscMatrix::identity(1);
    let A = CscMatrix::from(&[[49.0], [-41.0]]);
    let b = [49.0, -82.0];
    let cones = [NonnegativeConeT(2)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &[0.0], &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);

    // Non-tolerance settings update must not trigger a rebuild or reset the solution.
    let mut non_tol = solver.settings().clone();
    non_tol.max_iter = 50;
    solver.update_settings(non_tol).unwrap();
    assert_eq!(solver.solution.status, SolverStatus::PrimalInfeasible);
    assert_eq!(solver.settings().max_iter, 50);

    // Tolerance update that still certifies must re-certify cleanly and keep the hook armed.
    let mut still_cert = solver.settings().clone();
    still_cert.tol_infeas_rel = 1e-7;
    solver.update_settings(still_cert).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);

    // A subsequent tighter tolerance update must still rebuild into IPM.
    let mut tighter = solver.settings().clone();
    tighter.tol_infeas_rel = 1e-20;
    solver.update_settings(tighter).unwrap();
    solver.solve();
    assert!(solver.solution.iterations > 0);
}

#[test]
fn test_presolve_infeasible_nonfinite_a_in_dropped_row() {
    let P = CscMatrix::identity(1);
    let q = [0.0];
    // Row 0 is a dropped infinite-bound row with a non-finite entry in A;
    // rows 1..3 form a clean contradiction (x_0 <= 1 and x_0 >= 2).
    let A = CscMatrix::from(&[[f64::INFINITY], [1.0], [-1.0]]);
    let b = [f64::INFINITY, 1.0, -2.0];
    let cones = [NonnegativeConeT(3)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_valid_farkas_certificate(&A, &b, &cones, &solver);
    assert_eq!(solver.solution.z[0], 0.0);
    assert_eq!(solver.info.res_primal_inf, 0.0);
}

#[test]
fn test_presolve_budget_exhaustion_falls_back_cleanly() {
    // 5 conflicting singleton pairs with 1-ULP inexact reciprocals under tol_infeas_rel = 1e-20,
    // plus a multi-column row so Pass 2 would run if budget exhaustion did not early-exit.
    let n = 5;
    let P = CscMatrix::identity(n);
    let q = vec![0.0; n];
    let mut rows = Vec::with_capacity(2 * n + 1);
    let mut b = Vec::with_capacity(2 * n + 1);
    for col in 0..n {
        let mut r_ub = vec![0.0; n];
        r_ub[col] = 49.0;
        rows.push(r_ub);
        b.push(49.0);

        let mut r_lb = vec![0.0; n];
        r_lb[col] = -41.0;
        rows.push(r_lb);
        b.push(-82.0);
    }
    rows.push(vec![1.0; n]);
    b.push(0.0);

    let A = CscMatrix::from(&rows);
    let cones = [NonnegativeConeT(2 * n + 1)];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .tol_infeas_rel(1e-20)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    assert!(!solver.data.is_presolve_infeasible());
    solver.solve();
    assert!(solver.solution.iterations > 0);
    assert!(matches!(
        solver.solution.status,
        SolverStatus::PrimalInfeasible | SolverStatus::AlmostPrimalInfeasible
    ));
}
