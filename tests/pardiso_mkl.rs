#![allow(non_snake_case)]
#![cfg(feature = "pardiso-mkl")]

use clarabel::{algebra::*, solver::*};

#[allow(clippy::type_complexity)]
fn sparse_qp_data() -> (
    CscMatrix<f64>,
    Vec<f64>,
    CscMatrix<f64>,
    Vec<f64>,
    Vec<SupportedConeT<f64>>,
) {
    // must be large enough that the factorization
    // depends on the number of threads
    let n = 3000;

    let (mut I, mut J, mut V) = (vec![], vec![], vec![]);
    for i in 0..n {
        for j in [i, (i * i) % n, (7 * i * i + 1) % n] {
            I.push(i);
            J.push(j);
            V.push(f64::cos((i + j) as f64));
        }
    }

    let P = CscMatrix::<f64>::identity(n);
    let c = vec![-1.; n];
    let A = CscMatrix::new_from_triplets(n, n, I, J, V);
    let b = vec![1.; n];
    let cones = vec![NonnegativeConeT(n)];

    (P, c, A, b, cones)
}

#[test]
fn test_mkl_max_threads() {
    let (P, c, A, b, cones) = sparse_qp_data();

    let settings = DefaultSettings::<f64>::default();
    let mut solver = DefaultSolver::new(&P, &c, &A, &b, &cones, settings).unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    let refobj = solver.solution.obj_val;

    // MKL keeps the thread count between solves, so a decreasing
    // sequence forces a change whatever the default count is
    for max_threads in [2, 1] {
        let settings = DefaultSettingsBuilder::default()
            .direct_solve_method("mkl".to_string())
            .max_threads(max_threads)
            .build();

        // MKL is loaded at runtime and may not be installed
        let Ok(settings) = settings else {
            return;
        };

        let mut solver = DefaultSolver::new(&P, &c, &A, &b, &cones, settings).unwrap();
        solver.solve();

        assert_eq!(solver.solution.status, SolverStatus::Solved);
        assert!(f64::abs(solver.solution.obj_val - refobj) <= 1e-4);
    }
}
