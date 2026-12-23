#![allow(non_snake_case)]

use super::*;
use crate::algebra::*;
use crate::solver::SupportedConeT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinearRowKind {
    None,
    Zero,
    Nonneg,
}

#[derive(Debug, Clone, Copy)]
struct ColBound<T> {
    val: T,
    row: usize,
    // Dual weight on `row` whose contribution to (A^T z)_col is:
    //   -1 for lower bounds (with b[row] * unit_z = -val)
    //   +1 for upper bounds (with b[row] * unit_z = +val)
    unit_z: T,
}

struct LinearRowScan<T> {
    row_kind: Vec<LinearRowKind>,
    row_nnz: Vec<u8>,
    row_single_col: Vec<usize>,
    row_single_val: Vec<T>,
}

struct ColumnBounds<T> {
    lb: Vec<Option<ColBound<T>>>,
    ub: Vec<Option<ColBound<T>>>,
    has_any_bound: bool,
    has_multi_linear_row: bool,
}

impl<T: FloatT> ColumnBounds<T> {
    // Lower bound on ||x||_2 + ||s||_2 implied by the singleton rows, using
    // ||x||_2 + ||s||_2 >= || |x| + |s| ||_2 with s aggregated by column.
    fn primal_norm_estimate(&self) -> T {
        let mut norm = T::zero();
        for (lb, ub) in self.lb.iter().zip(&self.ub) {
            let mut size = T::zero();
            for (bound, sign) in [(lb, T::one()), (ub, -T::one())] {
                if let &Some(ColBound { val, unit_z, .. }) = bound {
                    // |x| + |val - x| / |unit_z| >= |val| / max(1, |unit_z|),
                    // and |x| >= |val| if the bound excludes zero
                    let slack_or_x = val.abs() / T::max(T::one(), unit_z.abs());
                    size = T::max(size, T::max(sign * val, slack_or_x));
                }
            }
            norm = norm.hypot(size);
        }
        norm
    }
}

enum CandidateResult<T> {
    Certified(Vec<T>, T),
    Rejected,
    BudgetExhausted,
}

const MAX_VERIFY_ATTEMPTS: usize = 4;

pub(super) fn detect_linear_infeasibility<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT<T>],
    reduce_map: Option<&PresolverRowReductionIndex>,
    infbound: T,
    settings: &DefaultSettings<T>,
) -> Option<(Vec<T>, T)> {
    let m = b.len();
    if m == 0 {
        return None;
    }

    let (row_kind, has_linear) = build_row_kinds(cones, b, reduce_map, infbound);
    if !has_linear {
        return None;
    }

    let scan = scan_linear_rows(A, row_kind);
    let mut verify_attempts = 0usize;
    let normb = kept_rhs_norm(b, reduce_map, infbound);

    let bounds = match check_empty_rows_and_collect_bounds(
        A,
        b,
        &scan,
        normb,
        settings,
        &mut verify_attempts,
    ) {
        Ok(bounds) => bounds,
        Err(result) => return result,
    };

    // Lower bound on the scaling of the IPM's relative primal residual
    let residual_scale = normb + bounds.primal_norm_estimate();

    match check_singleton_conflicts(
        A,
        b,
        &scan.row_kind,
        &bounds,
        residual_scale,
        settings,
        &mut verify_attempts,
    ) {
        CandidateResult::Certified(z, res) => return Some((z, res)),
        CandidateResult::BudgetExhausted => return None,
        CandidateResult::Rejected => {}
    }

    if !bounds.has_any_bound || !bounds.has_multi_linear_row {
        return None;
    }

    check_row_activity_conflicts(
        A,
        b,
        &scan,
        &bounds,
        residual_scale,
        settings,
        &mut verify_attempts,
    )
}

// max(1, ||b||_inf) over the rows passed to the IPM, including nonlinear cones.
fn kept_rhs_norm<T: FloatT>(
    b: &[T],
    reduce_map: Option<&PresolverRowReductionIndex>,
    infbound: T,
) -> T {
    b.iter()
        .enumerate()
        .filter(|&(i, bi)| {
            bi.is_finite() && bi.abs() <= infbound && reduce_map.map_or(true, |m| m.keep_logical[i])
        })
        .fold(T::one(), |acc, (_, bi)| T::max(acc, bi.abs()))
}

fn build_row_kinds<T: FloatT>(
    cones: &[SupportedConeT<T>],
    b: &[T],
    reduce_map: Option<&PresolverRowReductionIndex>,
    infbound: T,
) -> (Vec<LinearRowKind>, bool) {
    let m = b.len();
    let mut row_kind = vec![LinearRowKind::None; m];
    let mut idx = 0;

    for cone in cones {
        let numel = cone.nvars();
        match cone {
            SupportedConeT::ZeroConeT(_) => {
                row_kind[idx..idx + numel].fill(LinearRowKind::Zero);
            }
            SupportedConeT::NonnegativeConeT(_) => {
                row_kind[idx..idx + numel].fill(LinearRowKind::Nonneg);
            }
            _ => {}
        }
        idx += numel;
    }

    if let Some(map) = reduce_map {
        for (kind, &keep) in row_kind.iter_mut().zip(map.keep_logical.iter()) {
            if !keep {
                *kind = LinearRowKind::None;
            }
        }
    }

    let mut has_linear = false;
    for (kind, &bi) in row_kind.iter_mut().zip(b.iter()) {
        if *kind != LinearRowKind::None {
            if !bi.is_finite() || bi > infbound {
                *kind = LinearRowKind::None;
            } else {
                has_linear = true;
            }
        }
    }

    (row_kind, has_linear)
}

// Pass 1: count effective nonzeros per linear row (clamped at 2) and record
// the column/value for singleton rows.
fn scan_linear_rows<T: FloatT>(
    A: &CscMatrix<T>,
    mut row_kind: Vec<LinearRowKind>,
) -> LinearRowScan<T> {
    let m = row_kind.len();
    let mut row_nnz = vec![0u8; m];
    let mut row_single_col = vec![0usize; m];
    let mut row_single_val = vec![T::zero(); m];

    for col in 0..A.n {
        for k in A.colptr[col]..A.colptr[col + 1] {
            let val = A.nzval[k];
            if val == T::zero() {
                continue;
            }
            let row = A.rowval[k];
            if row_kind[row] == LinearRowKind::None {
                continue;
            }
            if !val.is_finite() {
                row_kind[row] = LinearRowKind::None;
                continue;
            }
            let count = row_nnz[row];
            if count == 0 {
                row_nnz[row] = 1;
                row_single_col[row] = col;
                row_single_val[row] = val;
            } else if count == 1 {
                row_nnz[row] = 2;
            }
        }
    }

    LinearRowScan {
        row_kind,
        row_nnz,
        row_single_col,
        row_single_val,
    }
}

fn try_verify_candidate<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    row_kind: &[LinearRowKind],
    mut z: Vec<T>,
    residual_scale: T,
    settings: &DefaultSettings<T>,
    verify_attempts: &mut usize,
) -> CandidateResult<T> {
    if *verify_attempts >= MAX_VERIFY_ATTEMPTS {
        return CandidateResult::BudgetExhausted;
    }
    *verify_attempts += 1;
    if let Some(res) =
        verify_primal_infeasibility_certificate(A, b, row_kind, &mut z, residual_scale, settings)
    {
        CandidateResult::Certified(z, res)
    } else if *verify_attempts >= MAX_VERIFY_ATTEMPTS {
        CandidateResult::BudgetExhausted
    } else {
        CandidateResult::Rejected
    }
}

// Check empty linear rows (0 <= b_i or 0 == b_i) and extract singleton column bounds.
fn check_empty_rows_and_collect_bounds<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    scan: &LinearRowScan<T>,
    residual_scale: T,
    settings: &DefaultSettings<T>,
    verify_attempts: &mut usize,
) -> Result<ColumnBounds<T>, Option<(Vec<T>, T)>> {
    let m = b.len();
    let n = A.n;
    let mut lb: Vec<Option<ColBound<T>>> = vec![None; n];
    let mut ub: Vec<Option<ColBound<T>>> = vec![None; n];
    let mut has_any_bound = false;
    let mut has_multi_linear_row = false;

    for i in 0..m {
        let kind = scan.row_kind[i];
        if kind == LinearRowKind::None {
            continue;
        }
        match scan.row_nnz[i] {
            0 => {
                let bi = b[i];
                let z_entry = match kind {
                    LinearRowKind::Nonneg if bi < -settings.tol_infeas_abs => Some(T::one()),
                    LinearRowKind::Zero if bi.abs() > settings.tol_infeas_abs => {
                        Some(if bi > T::zero() { -T::one() } else { T::one() })
                    }
                    _ => None,
                };
                if let Some(zi) = z_entry {
                    let mut z = vec![T::zero(); m];
                    z[i] = zi;
                    match try_verify_candidate(
                        A,
                        b,
                        &scan.row_kind,
                        z,
                        residual_scale,
                        settings,
                        verify_attempts,
                    ) {
                        CandidateResult::Certified(z, res) => return Err(Some((z, res))),
                        CandidateResult::BudgetExhausted => return Err(None),
                        CandidateResult::Rejected => {}
                    }
                }
            }
            1 => {
                let col = scan.row_single_col[i];
                let a = scan.row_single_val[i];
                let bound = b[i] / a;
                let inv_a = a.recip();
                if !bound.is_finite() || !inv_a.is_finite() {
                    continue;
                }

                if a > T::zero() {
                    // Upper bound x_col <= bound (Zero and Nonneg), unit_z = 1 / a > 0
                    if ub[col].map_or(true, |cur| bound < cur.val) {
                        ub[col] = Some(ColBound {
                            val: bound,
                            row: i,
                            unit_z: inv_a,
                        });
                        has_any_bound = true;
                    }
                    // Lower bound x_col >= bound (Zero only), unit_z = -1 / a < 0
                    if kind == LinearRowKind::Zero && lb[col].map_or(true, |cur| bound > cur.val) {
                        lb[col] = Some(ColBound {
                            val: bound,
                            row: i,
                            unit_z: -inv_a,
                        });
                        has_any_bound = true;
                    }
                } else {
                    // a < 0: Lower bound x_col >= bound (Zero and Nonneg), unit_z = -1 / a > 0
                    if lb[col].map_or(true, |cur| bound > cur.val) {
                        lb[col] = Some(ColBound {
                            val: bound,
                            row: i,
                            unit_z: -inv_a,
                        });
                        has_any_bound = true;
                    }
                    // Upper bound x_col <= bound (Zero only), unit_z = 1 / a < 0
                    if kind == LinearRowKind::Zero && ub[col].map_or(true, |cur| bound < cur.val) {
                        ub[col] = Some(ColBound {
                            val: bound,
                            row: i,
                            unit_z: inv_a,
                        });
                        has_any_bound = true;
                    }
                }
            }
            _ => {
                has_multi_linear_row = true;
            }
        }
    }

    Ok(ColumnBounds {
        lb,
        ub,
        has_any_bound,
        has_multi_linear_row,
    })
}

// Singleton bound conflict check: l_j > u_j
fn check_singleton_conflicts<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    row_kind: &[LinearRowKind],
    bounds: &ColumnBounds<T>,
    residual_scale: T,
    settings: &DefaultSettings<T>,
    verify_attempts: &mut usize,
) -> CandidateResult<T> {
    let m = b.len();
    for (lb_opt, ub_opt) in bounds.lb.iter().zip(bounds.ub.iter()) {
        if let (Some(lb), Some(ub)) = (lb_opt, ub_opt) {
            let tol = settings.tol_feas * T::max(T::one(), T::max(lb.val.abs(), ub.val.abs()));
            if lb.val > ub.val + tol {
                let mut z = vec![T::zero(); m];
                z[lb.row] += lb.unit_z;
                z[ub.row] += ub.unit_z;
                match try_verify_candidate(
                    A,
                    b,
                    row_kind,
                    z,
                    residual_scale,
                    settings,
                    verify_attempts,
                ) {
                    CandidateResult::Rejected => {}
                    done => return done,
                }
            }
        }
    }
    CandidateResult::Rejected
}

// Pass 2: 1-pass row-activity bounds for linear rows with nnz >= 2.
fn check_row_activity_conflicts<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    scan: &LinearRowScan<T>,
    bounds: &ColumnBounds<T>,
    residual_scale: T,
    settings: &DefaultSettings<T>,
    verify_attempts: &mut usize,
) -> Option<(Vec<T>, T)> {
    let m = b.len();
    let n = A.n;
    let mut min_act = vec![T::zero(); m];
    let mut min_valid = vec![false; m];
    let mut max_act = vec![T::zero(); m];
    let mut max_valid = vec![false; m];

    for i in 0..m {
        if scan.row_nnz[i] >= 2 {
            match scan.row_kind[i] {
                LinearRowKind::Zero => {
                    min_valid[i] = true;
                    max_valid[i] = true;
                }
                LinearRowKind::Nonneg => {
                    min_valid[i] = true;
                }
                LinearRowKind::None => {}
            }
        }
    }

    for col in 0..n {
        let lb = bounds.lb[col];
        let ub = bounds.ub[col];
        for k in A.colptr[col]..A.colptr[col + 1] {
            let val = A.nzval[k];
            if val == T::zero() {
                continue;
            }
            let row = A.rowval[k];
            if scan.row_nnz[row] < 2 || scan.row_kind[row] == LinearRowKind::None {
                continue;
            }

            let (lo, hi) = if val > T::zero() { (lb, ub) } else { (ub, lb) };
            if min_valid[row] {
                if let Some(bound) = lo {
                    min_act[row] += val * bound.val;
                } else {
                    min_valid[row] = false;
                }
            }
            if max_valid[row] {
                if let Some(bound) = hi {
                    max_act[row] += val * bound.val;
                } else {
                    max_valid[row] = false;
                }
            }
        }
    }

    // An upper-activity violation of an equality is a lower-activity
    // violation of the negated row. Only equalities can have max_valid set.
    for i in 0..m {
        for (valid, activity, sign) in [
            (min_valid[i], min_act[i], T::one()),
            (max_valid[i], -max_act[i], -T::one()),
        ] {
            if !valid || !activity.is_finite() {
                continue;
            }
            let tol = settings.tol_feas * T::max(T::one(), T::max(b[i].abs(), activity.abs()));
            if activity > sign * b[i] + tol {
                let z = build_row_activity_certificate(A, bounds, m, i, sign)?;
                match try_verify_candidate(
                    A,
                    b,
                    &scan.row_kind,
                    z,
                    residual_scale,
                    settings,
                    verify_attempts,
                ) {
                    CandidateResult::Certified(z, res) => return Some((z, res)),
                    CandidateResult::BudgetExhausted => return None,
                    CandidateResult::Rejected => {}
                }
            }
        }
    }

    None
}

fn build_row_activity_certificate<T: FloatT>(
    A: &CscMatrix<T>,
    bounds: &ColumnBounds<T>,
    m: usize,
    row: usize,
    sign: T,
) -> Option<Vec<T>> {
    let mut z = vec![T::zero(); m];
    z[row] = sign;
    for col in 0..A.n {
        for k in A.colptr[col]..A.colptr[col + 1] {
            if A.rowval[k] != row || A.nzval[k] == T::zero() {
                continue;
            }
            let val = sign * A.nzval[k];
            let bound = if val > T::zero() {
                bounds.lb[col]?
            } else {
                bounds.ub[col]?
            };
            z[bound.row] += val.abs() * bound.unit_z;
        }
    }
    Some(z)
}

// Compensate cancellation and skip zero multipliers on dropped infinite bounds.
fn certificate_dot<T: FloatT>(b: &[T], z: &[T]) -> Option<(T, T)> {
    let mut sum = T::zero();
    let mut compensation = T::zero();
    let mut magnitude = T::zero();
    for (&bi, &zi) in b.iter().zip(z) {
        if zi != T::zero() {
            let term = bi * zi;
            magnitude += term.abs();
            let y = term - compensation;
            let next = sum + y;
            compensation = (next - sum) - y;
            sum = next;
        }
    }
    (sum.is_finite() && magnitude.is_finite()).then_some((sum, magnitude))
}

// Compute ||A^T z||_2 / max(1, ||z||_2), skipping zero multipliers so non-finite
// entries in excluded or dropped rows do not poison the residual.
fn certificate_residual<T: FloatT>(A: &CscMatrix<T>, z: &[T], normz: T) -> Option<T> {
    let mut residual = vec![T::zero(); A.n];
    for (col, acc) in residual.iter_mut().enumerate() {
        for k in A.colptr[col]..A.colptr[col + 1] {
            let z_row = z[A.rowval[k]];
            if z_row != T::zero() {
                *acc += A.nzval[k] * z_row;
            }
        }
        if !acc.is_finite() {
            return None;
        }
    }
    let res = residual.norm() / T::max(T::one(), normz);
    res.is_finite().then_some(res)
}

fn verify_primal_infeasibility_certificate<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    row_kind: &[LinearRowKind],
    z: &mut [T],
    residual_scale: T,
    settings: &DefaultSettings<T>,
) -> Option<T> {
    let m = b.len();
    debug_assert_eq!(z.len(), m);
    debug_assert_eq!(row_kind.len(), m);

    for i in 0..m {
        let zi = z[i];
        if !zi.is_finite() {
            return None;
        }
        match row_kind[i] {
            LinearRowKind::None => {
                if zi != T::zero() {
                    return None;
                }
            }
            LinearRowKind::Nonneg => {
                if zi < T::zero() {
                    return None;
                }
            }
            LinearRowKind::Zero => {}
        }
    }

    let (bz, bz_abs) = certificate_dot(b, z)?;
    let min_neg_bz = T::max(
        settings.tol_infeas_abs,
        T::max(settings.tol_infeas_rel, T::epsilon() * (64.0).as_T()) * bz_abs,
    );
    if bz >= -min_neg_bz {
        return None;
    }

    // Rescale z so that b^T z == -1
    let scale = (-bz).recip();
    if !scale.is_finite() || scale <= T::zero() {
        return None;
    }

    z.scale(scale);
    let normz = z.norm();
    if !normz.is_finite() {
        return None;
    }

    // With b^T z = -1, every x and s in K satisfies ||Ax + s - b||_2 >= 1/||z||_2.
    // Leave the problem to the IPM if it could accept a residual that small.
    if normz * settings.tol_feas * residual_scale >= T::one() {
        return None;
    }

    // Rounding the scaled entries can spoil normalization, especially for f32.
    let (normalized_bz, _) = certificate_dot(b, z)?;
    let normalization_tol = T::max((1e-6).as_T(), T::epsilon() * (1000.).as_T());
    if (normalized_bz + T::one()).abs() > normalization_tol {
        return None;
    }

    let res = certificate_residual(A, z, normz)?;
    DefaultInfo::is_primal_infeasible(
        res,
        normalized_bz,
        settings.tol_infeas_abs,
        settings.tol_infeas_rel,
    )
    .then_some(res)
}
