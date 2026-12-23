use super::*;
use crate::solver::core::callbacks::SolverCallbacks;
use crate::solver::traits::Settings;
use crate::{
    io::ConfigurablePrintTarget,
    solver::core::{
        cones::{CompositeCone, SupportedConeT},
        kktsolvers::HasLinearSolverInfo,
        traits::ProblemData,
        SettingsError, Solver,
    },
};
use thiserror::Error;

use crate::algebra::*;
use crate::timers::*;

/// Solver for problems in standard conic program form
pub type DefaultSolver<T = f64> = Solver<
    T,
    DefaultProblemData<T>,
    DefaultVariables<T>,
    DefaultResiduals<T>,
    DefaultKKTSystem<T>,
    CompositeCone<T>,
    DefaultInfo<T>,
    DefaultSolution<T>,
    DefaultSettings<T>,
>;

/// Error types returned by the DefaultSolver

#[derive(Error, Debug)]
/// Error type returned by settings validation
pub enum SolverError {
    /// An error attributable to one of the fields
    #[error("Bad input data: {0}")]
    BadInputData(&'static str),

    /// Error from settings validation with details
    #[error("Bad settings: {0}")]
    SettingsError(#[from] SettingsError),

    /// Error from I/O operations
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),

    /// Error from JSON parsing/serialization
    #[error("JSON error: {0}")]
    JsonError(#[from] serde_json::Error),
}

impl<T> DefaultSolver<T>
where
    T: FloatT,
{
    pub fn new(
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT<T>],
        settings: DefaultSettings<T>,
    ) -> Result<Self, SolverError> {
        //sanity check problem dimensions
        check_dimensions(P, q, A, b, cones)?;
        //sanity check settings
        settings.validate()?;
        Ok(Self::setup(
            P,
            q,
            A,
            b,
            cones,
            settings,
            crate::get_infinity(),
        ))
    }

    fn update_presolved_settings(&mut self, settings: DefaultSettings<T>) {
        if self.data.presolve_needs_rebuild(&self.settings, &settings) {
            self.rebuild(settings);
        } else {
            self.settings = settings;
        }
    }

    /// Complete the setup skipped by a presolve infeasibility certificate.
    pub(super) fn resume_setup(&mut self) {
        let presolve_enable = self.settings.presolve_enable;
        let mut settings = self.settings.clone();
        settings.presolve_enable = false;
        self.rebuild(settings);
        self.settings.presolve_enable = presolve_enable;
    }

    // Repeat setup from the unscaled model retained by a certified solver. As
    // with any other update, the last solution and info stay until the next solve.
    fn rebuild(&mut self, settings: DefaultSettings<T>) {
        let infbound = self
            .data
            .presolver
            .as_ref()
            .map_or_else(crate::get_infinity, |p| p.infbound);
        let mut next = Self::setup(
            &self.data.P,
            &self.data.q,
            &self.data.A,
            &self.data.b,
            &self.data.cones,
            settings,
            infbound,
        );
        std::mem::swap(&mut next.callbacks, &mut self.callbacks);
        std::mem::swap(&mut next.solution, &mut self.solution);
        std::mem::swap(&mut next.info, &mut self.info);
        next.info.linsolver = std::mem::take(&mut self.info.linsolver);
        if let Some(res) = next.data.presolve_infeasibility_residual() {
            next.info.res_primal_inf = res;
        }
        *self = next;
    }

    fn setup(
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT<T>],
        settings: DefaultSettings<T>,
        infbound: f64,
    ) -> Self {
        let mut timers = Timers::default();
        let mut output;
        let mut info = DefaultInfo::<T>::new();

        timeit! {timers => "setup"; {

        // user facing results go here.
        let solution = DefaultSolution::<T>::new(A.n, A.m);

        // presolve / chordal decomposition if needed,
        // then take an internal copy of the problem data
        let mut data;
        timeit!{timers => "presolve"; {
            data = DefaultProblemData::<T>::new_with_infbound(
                P, q, A, b, cones, &settings, infbound,
            );
        }}

        // On the presolve-infeasible fast path, `data` retains the unscaled
        // model (for JSON export and tolerance rebuilds) and `solution` has full
        // dimensions, while internal IPM workspaces (`cones`, `variables`,
        // `residuals`, `kktsystem`) remain unallocated / zero-sized.
        let infeasible = data.is_presolve_infeasible();
        let (n, m, cone_types) = if infeasible {
            (0, 0, &[][..])
        } else {
            (data.n, data.m, data.cones.as_slice())
        };
        let cones = CompositeCone::<T>::new(cone_types);
        assert_eq!(cones.numel, m);
        let variables = DefaultVariables::<T>::new(n,m);
        let residuals = DefaultResiduals::<T>::new(n,m);

        let kktsystem;
        if let Some(res) = data.presolve_infeasibility_residual() {
            kktsystem = DefaultKKTSystem::<T>::new_empty();
            info.res_primal_inf = res;
            info.cost_primal = T::nan();
            info.cost_dual = T::nan();
            info.res_primal = T::nan();
            info.res_dual = T::nan();
        } else {
            // equilibrate problem data immediately on setup.
            // this prevents multiple equlibrations if solve!
            // is called more than once.
            timeit!{timers => "equilibration"; {
                data.equilibrate(&cones,&settings);
            }}

            timeit!{timers => "kktinit"; {
                kktsystem = DefaultKKTSystem::<T>::new(&data,&cones,&settings);
            }}
        }
        info.linsolver = kktsystem.linear_solver_info();

        // work variables for assembling step direction LHS/RHS
        let step_rhs  = DefaultVariables::<T>::new(n,m);
        let step_lhs  = DefaultVariables::<T>::new(n,m);
        let prev_vars = DefaultVariables::<T>::new(n,m);

        // configure empty user callbacks

        output = Self{
            data,variables,residuals,kktsystem,
            step_lhs,step_rhs,prev_vars,info,
            solution,cones,settings,
            timers: None,
            callbacks: SolverCallbacks::default(),
            on_settings_update: infeasible.then_some(Self::update_presolved_settings),
            phantom: std::marker::PhantomData };

        }} //end "setup" timer.

        //now that the timer is finished we can swap our
        //timer object into the solver structure
        output.timers.replace(timers);

        output
    }
}

fn check_dimensions<T: FloatT>(
    P: &CscMatrix<T>,
    q: &[T],
    A: &CscMatrix<T>,
    b: &[T],
    cone_types: &[SupportedConeT<T>],
) -> Result<(), SolverError> {
    let m = b.len();
    let n = q.len();
    let p = cone_types.iter().fold(0, |acc, cone| acc + cone.nvars());

    if m != A.nrows() {
        return Err(SolverError::BadInputData("A and b incompatible dimensions"));
    }
    if p != m {
        return Err(SolverError::BadInputData(
            "Constraint dimensions inconsistent with size of cones",
        ));
    }
    if n != A.ncols() {
        return Err(SolverError::BadInputData("A and q incompatible dimensions"));
    }
    if n != P.ncols() {
        return Err(SolverError::BadInputData("P and q incompatible dimensions"));
    }
    if !P.is_square() {
        return Err(SolverError::BadInputData("P not square"));
    }

    Ok(())
}

impl<T> ConfigurablePrintTarget for DefaultSolver<T>
where
    T: FloatT,
{
    fn print_to_stdout(&mut self) {
        self.info.print_to_stdout();
    }
    fn print_to_file(&mut self, file: std::fs::File) {
        self.info.print_to_file(file)
    }
    fn print_to_stream(&mut self, stream: Box<dyn std::io::Write + Send + Sync>) {
        self.info.print_to_stream(stream)
    }
    fn print_to_sink(&mut self) {
        self.info.print_to_sink()
    }
    fn print_to_buffer(&mut self) {
        self.info.print_to_buffer();
    }
    fn get_print_buffer(&mut self) -> std::io::Result<String> {
        self.info.get_print_buffer()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::IPSolver;

    #[test]
    fn test_presolve_rebuild_preserves_original_infbound() {
        let P = CscMatrix::identity(1);
        let q = [0.0];
        let mut settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .build()
            .unwrap();

        // 1. Dropped NonnegativeConeT row with custom infbound < b[0] < global get_infinity().
        let A = CscMatrix::from(&[[1.0], [49.0], [-41.0]]);
        let b = [1e12, 49.0, -82.0];
        let cones = [SupportedConeT::NonnegativeConeT(3)];
        let custom_inf = 1e10;
        assert!(custom_inf < b[0] && b[0] < crate::get_infinity());

        let mut solver = DefaultSolver::setup(&P, &q, &A, &b, &cones, settings.clone(), custom_inf);
        assert!(solver.data.is_presolve_infeasible());

        settings.tol_infeas_rel = 1e-20;
        solver.update_settings(settings.clone()).unwrap();
        assert!(!solver.data.is_presolve_infeasible());
        assert_eq!(solver.data.m, 2);
        assert_eq!(solver.data.presolver.as_ref().unwrap().infbound, custom_inf);
        solver.solve();
        assert!(solver.solution.iterations > 0);

        // 2. ZeroConeT row above custom infbound stays excluded from presolve
        //    and is capped to the original infbound (not global get_infinity()).
        let A_eq = CscMatrix::from(&[[0.0], [49.0], [-41.0]]);
        let cones_eq = [
            SupportedConeT::ZeroConeT(1),
            SupportedConeT::NonnegativeConeT(2),
        ];
        let mut eq_settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .equilibrate_enable(false)
            .build()
            .unwrap();
        let mut solver_eq = DefaultSolver::setup(
            &P,
            &q,
            &A_eq,
            &b,
            &cones_eq,
            eq_settings.clone(),
            custom_inf,
        );
        assert!(solver_eq.data.is_presolve_infeasible());

        eq_settings.tol_infeas_rel = 1e-20;
        solver_eq.update_settings(eq_settings).unwrap();
        assert!(!solver_eq.data.is_presolve_infeasible());
        assert_eq!(solver_eq.data.b[0], custom_inf);
    }
}
