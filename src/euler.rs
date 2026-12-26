//! Euler method (first-order explicit).
//!
//! Solves the initial value problem
//! ```text
//! dy/dx = f(x, y),  y(x₀) = y₀
//! ```
//! using the forward Euler scheme:
//! ```text
//! y_{n+1} = y_n + h · f(x_n, y_n)
//! ```
//!
//! Global truncation error: O(h).

use crate::OdeError;

/// The `x` grid and the value at each grid point, or why there is none.
pub type ScalarResult = Result<(Vec<f64>, Vec<f64>), OdeError>;

/// Solve an IVP using the forward Euler method.
///
/// # Arguments
///
/// * `f`    — Right-hand side `dy/dx = f(x, y)`.
/// * `x0`   — Initial independent variable.
/// * `y0`   — Initial value.
/// * `x_end`— Terminal value of the independent variable.
/// * `n`    — Number of steps (≥ 1).
///
/// # Returns
///
/// `(xs, ys)` — vectors of `x` and `y` values at each step.
///
///
/// # Errors
///
/// [`OdeError`] if `n` is zero or too large, an input is not finite, or a
/// value stops being finite.
pub fn solve(f: &dyn Fn(f64, f64) -> f64, x0: f64, y0: f64, x_end: f64, n: usize) -> ScalarResult {
    let (xs, ys) = crate::system::euler(&|x, y| vec![f(x, y[0])], x0, &[y0], x_end, n)?;
    Ok((xs, ys.into_iter().map(|y| y[0]).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// dy/dx = 0  →  y = y0 (constant)
    #[test]
    fn constant_rhs() {
        let f = |_x: f64, _y: f64| 0.0_f64;
        let (_xs, ys) = solve(&f, 0.0, 5.0, 1.0, 10).unwrap();
        assert_eq!(ys.len(), 11);
        for &y in &ys {
            assert!((y - 5.0).abs() < 1e-12, "y = {y}, expected 5.0");
        }
    }

    /// dy/dx = 1  →  y = x + y0
    #[test]
    fn linear_rhs() {
        let f = |_x: f64, _y: f64| 1.0;
        let (_, ys) = solve(&f, 0.0, 0.0, 2.0, 200).unwrap();
        assert!((ys[200] - 2.0).abs() < 1e-4);
    }

    /// dy/dx = y  →  y = e^x
    #[test]
    fn exponential_growth() {
        let f = |_x: f64, y: f64| y;
        let (_, ys) = solve(&f, 0.0, 1.0, 1.0, 10_000).unwrap();
        let exact = 1.0_f64.exp();
        assert!(
            (ys[10_000] - exact).abs() < 2e-4,
            "got {}, exact {}",
            ys[10_000],
            exact
        );
    }

    /// Euler is first order: error ∝ h
    #[test]
    fn convergence_order_euler() {
        let f = |_x: f64, y: f64| y;
        let exact = 1.0_f64.exp();
        let e1 = (solve(&f, 0.0, 1.0, 1.0, 100).unwrap().1[100] - exact).abs();
        let e2 = (solve(&f, 0.0, 1.0, 1.0, 200).unwrap().1[200] - exact).abs();
        let ratio = e1 / e2;
        // ratio should be ~2 for first-order method
        assert!(
            ratio > 1.6 && ratio < 2.6,
            "convergence ratio = {ratio}, expected ~2"
        );
    }

    /// dy/dx = -y  →  y = e^{-x}
    #[test]
    fn exponential_decay() {
        let f = |_x: f64, y: f64| -y;
        let (_, ys) = solve(&f, 0.0, 1.0, 1.0, 10_000).unwrap();
        let exact = (-1.0_f64).exp();
        assert!((ys[10_000] - exact).abs() < 1e-4);
    }

    /// dy/dx = 2x  →  y = x² + y0
    #[test]
    fn quadratic_rhs() {
        let f = |x: f64, _y: f64| 2.0 * x;
        let (_, ys) = solve(&f, 0.0, 0.0, 3.0, 10_000).unwrap();
        let exact = 9.0;
        assert!((ys[10_000] - exact).abs() < 1e-2);
    }

    #[test]
    fn zero_steps_is_an_error() {
        let f = |_x, _y| 0.0;
        assert!(solve(&f, 0.0, 1.0, 1.0, 0).is_err());
    }

    #[test]
    fn single_step() {
        let f = |_x, y| y;
        let (xs, ys) = solve(&f, 0.0, 1.0, 1.0, 1).unwrap();
        assert_eq!(xs.len(), 2);
        assert_eq!(ys.len(), 2);
        // Euler single step: y = 1 + 1*1 = 2
        assert!((ys[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn negative_direction() {
        // integrate backwards from x=1 to x=0
        let f = |_x, y| y;
        let (_, ys) = solve(&f, 1.0, 1.0_f64.exp(), 0.0, 10_000).unwrap();
        // exact: y(0) = 1
        assert!((ys[10_000] - 1.0).abs() < 1e-3);
    }

    /// dy/dx = cos(x) → y = sin(x) + C
    #[test]
    fn trigonometric_rhs() {
        let f = |x: f64, _y: f64| x.cos();
        let (_, ys) = solve(&f, 0.0, 0.0, std::f64::consts::PI / 2.0, 10_000).unwrap();
        let exact = 1.0;
        assert!((ys[10_000] - exact).abs() < 1e-3);
    }
}
