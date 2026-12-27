//! Adams-Bashforth 2-step explicit multistep method.
//!
//! Requires a bootstrap step (computed with RK4) to start.
//!
//! ```text
//! y_{n+1} = y_n + (h/2)(3·f(x_n, y_n) - f(x_{n-1}, y_{n-1}))
//! ```
//!
//! Local truncation error: O(h³), global: O(h²).

use crate::OdeError;

/// The `x` grid and the value at each grid point, or why there is none.
pub type ScalarResult = Result<(Vec<f64>, Vec<f64>), OdeError>;

/// Solve an IVP using the 2-step Adams-Bashforth method.
///
/// The first step is bootstrapped with a single RK4 step.
///
/// # Arguments
///
/// * `f`     — Right-hand side.
/// * `x0`    — Initial x.
/// * `y0`    — Initial y.
/// * `x_end` — Terminal x.
/// * `n`     — Number of steps (≥ 2 for AB2 to be used; if `n == 1`, falls back to Euler).
///
/// # Returns
///
/// `(xs, ys)` — all computed points.
///
/// # Errors
///
/// [`OdeError`] if `n` is zero or too large, an input is not finite, or a
/// value stops being finite.
pub fn solve(f: &dyn Fn(f64, f64) -> f64, x0: f64, y0: f64, x_end: f64, n: usize) -> ScalarResult {
    let (xs, ys) = crate::system::adams_bashforth(&|x, y| vec![f(x, y[0])], x0, &[y0], x_end, n)?;
    Ok((xs, ys.into_iter().map(|y| y[0]).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_growth() {
        let f = |_x: f64, y: f64| y;
        let (_, ys) = solve(&f, 0.0, 1.0, 1.0, 100).unwrap();
        let exact = 1.0_f64.exp();
        assert!((ys[100] - exact).abs() < 5e-4);
    }

    #[test]
    fn convergence_order() {
        let f = |_x: f64, y: f64| y;
        let exact = 1.0_f64.exp();
        let e1 = (solve(&f, 0.0, 1.0, 1.0, 50).unwrap().1[50] - exact).abs();
        let e2 = (solve(&f, 0.0, 1.0, 1.0, 100).unwrap().1[100] - exact).abs();
        let ratio = e1 / e2;
        // AB2 is second order: ratio should be ~4 (2²)
        assert!(ratio > 2.5 && ratio < 7.0, "ratio = {ratio}");
    }

    #[test]
    fn constant_rhs() {
        let f = |_x, _y| 0.0;
        let (_, ys) = solve(&f, 0.0, 10.0, 1.0, 10).unwrap();
        for &y in &ys {
            assert!((y - 10.0).abs() < 1e-12);
        }
    }

    #[test]
    fn linear_rhs() {
        let f = |_x, _y| 3.0;
        let (_, ys) = solve(&f, 0.0, 0.0, 2.0, 100).unwrap();
        assert!((ys[100] - 6.0).abs() < 1e-8);
    }

    #[test]
    fn sinusoidal_rhs() {
        let f = |x: f64, _y: f64| x.cos();
        let (_, ys) = solve(&f, 0.0, 0.0, std::f64::consts::PI / 2.0, 200).unwrap();
        assert!((ys[200] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn exponential_decay() {
        let f = |_x: f64, y: f64| -y;
        let (_, ys) = solve(&f, 0.0, 1.0, 1.0, 200).unwrap();
        assert!((ys[200] - (-1.0_f64).exp()).abs() < 1e-5);
    }

    #[test]
    fn single_step_fallback() {
        let f = |_x, y| y;
        let (xs, ys) = solve(&f, 0.0, 1.0, 1.0, 1).unwrap();
        assert_eq!(xs.len(), 2);
        assert_eq!(ys.len(), 2);
    }

    #[test]
    fn zero_steps_is_an_error() {
        let f = |_x, _y| 0.0;
        assert!(solve(&f, 0.0, 1.0, 1.0, 0).is_err());
    }

    #[test]
    fn quadratic_rhs() {
        let f = |x: f64, _y: f64| 2.0 * x;
        let (_, ys) = solve(&f, 0.0, 0.0, 3.0, 200).unwrap();
        assert!((ys[200] - 9.0).abs() < 1e-4);
    }

    #[test]
    fn negative_direction() {
        let f = |_x, y| y;
        let (_, ys) = solve(&f, 1.0, 1.0_f64.exp(), 0.0, 200).unwrap();
        assert!((ys[200] - 1.0).abs() < 1e-3);
    }
}
