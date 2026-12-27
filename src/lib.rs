//! # numerics-ode
//!
//! Small ordinary differential equation (ODE) solvers in pure Rust with no
//! dependencies.
//!
//! ## Solvers
//!
//! - **Euler** — first order, fixed step.
//! - **RK4** — classical fourth-order Runge-Kutta, fixed step.
//! - **Adams-Bashforth** — second-order two-step method, fixed step.
//! - **Dormand-Prince** — embedded RK4(5) with adaptive step size (scalar only).
//!
//! Euler, RK4 and Adams-Bashforth also work on systems (see [`system`]).
//! Every solver returns an [`OdeError`] instead of a partial or non-finite answer.
//!
//! ## Example
//!
//! ```
//! use numerics_ode::rk4;
//!
//! let f = |_x: f64, y: f64| y; // dy/dx = y
//! let (xs, ys) = rk4::solve(&f, 0.0, 1.0, 1.0, 100).unwrap();
//! assert_eq!(xs[100], 1.0);
//! assert!((ys[100] - (1.0_f64).exp()).abs() < 1e-8);
//! ```

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod error;
pub use error::OdeError;

/// Largest number of values (grid points times state size) a fixed-step solve stores.
pub const MAX_VALUES: usize = 10_000_000;

pub mod adams_bashforth;
pub mod dormand_prince;
pub mod euler;
pub mod rk4;
pub mod system;

pub use adams_bashforth::solve as adams_bashforth_solve;
pub use dormand_prince::solve_adaptive as dormand_prince_solve;
pub use euler::solve as euler_solve;
pub use rk4::solve as rk4_solve;
