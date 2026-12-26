#![allow(non_snake_case)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use clarabel::algebra::*;
use clarabel::solver::*;

struct CountingAllocator;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn test_reused_solver_does_not_allocate_on_solve() {
    let n = 14;
    let P = CscMatrix::identity(n);
    let mut q = vec![-1.0; n];

    let mut A_neg = CscMatrix::identity(n);
    A_neg.negate();
    let A_pos = CscMatrix::identity(n);
    let A = CscMatrix::vcat(&A_neg, &A_pos).unwrap();
    let b = vec![1.0; 2 * n];
    let cones = vec![NonnegativeConeT(n), NonnegativeConeT(n)];

    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .presolve_enable(false)
        .input_sparse_dropzeros(false)
        .build()
        .unwrap();

    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    // Warm up solver and timer map entries on the initial solve.
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);

    let mut P_updated = P.to_triu();

    for iter in 1..=5 {
        P_updated.nzval[0] = 1.0 + 0.1 * iter as f64;
        q[0] = -1.0 - 0.1 * iter as f64;
        solver.update_P(&P_updated.nzval).unwrap();
        solver.update_q(&q).unwrap();

        ALLOC_COUNT.store(0, Ordering::SeqCst);
        ALLOC_BYTES.store(0, Ordering::SeqCst);
        COUNTING.store(true, Ordering::SeqCst);
        solver.solve();
        COUNTING.store(false, Ordering::SeqCst);

        let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
        let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        assert_eq!(
            allocs, 0,
            "reused solve #{iter} made {allocs} heap allocation(s) ({bytes} bytes)"
        );
    }
}
