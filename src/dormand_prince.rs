//! Dormand-Prince method (DOPRI5) — embedded RK4(5) with adaptive step-size control.
//!
//! Uses the 7-stage FSAL (First Same As Last) Dormand-Prince coefficients.
//! Step size is adapted based on the local error estimate from the embedded 4th/5th order pair.

use crate::OdeError;

/// Most step attempts one adaptive solve will make, whatever `max_steps` says.
pub const MAX_STEPS: usize = 10_000_000;

/// Result of an adaptive ODE solve.
#[derive(Debug, Clone)]
pub struct AdaptiveResult {
    /// x values at accepted steps.
    pub xs: Vec<f64>,
    /// y values at accepted steps.
    pub ys: Vec<f64>,
    /// Number of rejected steps.
    pub rejected_steps: usize,
    /// Number of accepted steps.
    pub accepted_steps: usize,
}

/// Solve an IVP using the Dormand-Prince RK4(5) method with adaptive step-size control.
///
/// # Arguments
///
/// * `f`       — Right-hand side `dy/dx = f(x, y)`.
/// * `x0`      — Initial x.
/// * `y0`      — Initial y.
/// * `x_end`   — Terminal x.
/// * `h_init`  — Initial step size guess (absolute value used).
/// * `tol`     — Largest accepted estimate of the absolute error of one step.
/// * `h_min`   — Minimum step size.
/// * `h_max`   — Maximum step size.
/// * `max_steps` — Safety limit on total step attempts.
///
/// # Returns
///
/// `AdaptiveResult` containing solution points and statistics. The last `x` is
/// exactly `x_end`; no step goes past it.
///
/// # Errors
///
/// [`OdeError`] if an argument is out of range (`tol` and `h_init` must be
/// positive, `0 <= h_min <= h_max`, `h_max > 0`), `f` returns a non-finite
/// value even at the smallest step, the tolerance cannot be met with a step of
/// `h_min`, or `x_end` is not reached within `max_steps` attempts (at most
/// [`MAX_STEPS`]).
#[allow(clippy::too_many_arguments)]
pub fn solve_adaptive(
    f: &dyn Fn(f64, f64) -> f64,
    x0: f64,
    y0: f64,
    x_end: f64,
    h_init: f64,
    tol: f64,
    h_min: f64,
    h_max: f64,
    max_steps: usize,
) -> Result<AdaptiveResult, OdeError> {
    if !(x0.is_finite() && y0.is_finite() && x_end.is_finite() && (x_end - x0).is_finite()) {
        return Err(OdeError::BadInput("x0, y0 and x_end must be finite"));
    }
    if !(tol > 0.0 && h_init.abs() > 0.0 && h_init.is_finite() && tol.is_finite()) {
        return Err(OdeError::BadInput("tol and h_init must be positive"));
    }
    if !(h_min >= 0.0 && h_max > 0.0 && h_min <= h_max) {
        return Err(OdeError::BadInput("need 0 <= h_min <= h_max and h_max > 0"));
    }
    // Dormand-Prince Butcher tableau coefficients
    const A: [[f64; 5]; 5] = [
        [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0],
        [
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
            0.0,
        ],
        [
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
        ],
    ];
    const B5: [f64; 6] = [
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    ];
    const E: [f64; 7] = [
        71.0 / 57600.0,
        0.0,
        -71.0 / 16695.0,
        71.0 / 1920.0,
        -17253.0 / 339200.0,
        22.0 / 525.0,
        -1.0 / 40.0,
    ];

    let mut xs = vec![x0];
    let mut ys = vec![y0];
    let mut x = x0;
    let mut y = y0;
    // signed step: positive for forward, negative for backward
    let sign = if x_end >= x0 { 1.0 } else { -1.0 };
    let mut h = h_init.abs().max(h_min).min(h_max);
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let mut total = 0usize;

    while x != x_end {
        if total >= max_steps.min(MAX_STEPS) {
            return Err(OdeError::MaxSteps { x });
        }
        // Never go past x_end, even when that step is shorter than h_min.
        let remaining = (x_end - x).abs();
        let last = h >= remaining;
        let size = if last { remaining } else { h };
        let step = sign * size;
        if x + step == x {
            return Err(OdeError::StepTooSmall { x });
        }

        let k1 = f(x, y);
        let k2 = f(x + step * A[0][0], y + step * A[0][0] * k1);
        let k3 = f(
            x + step * (A[1][0] + A[1][1]),
            y + step * (A[1][0] * k1 + A[1][1] * k2),
        );
        let k4 = f(
            x + step * (A[2][0] + A[2][1] + A[2][2]),
            y + step * (A[2][0] * k1 + A[2][1] * k2 + A[2][2] * k3),
        );
        let k5 = f(
            x + step * (A[3][0] + A[3][1] + A[3][2] + A[3][3]),
            y + step * (A[3][0] * k1 + A[3][1] * k2 + A[3][2] * k3 + A[3][3] * k4),
        );
        let k6 = f(
            x + step * (A[4][0] + A[4][1] + A[4][2] + A[4][3] + A[4][4]),
            y + step * (A[4][0] * k1 + A[4][1] * k2 + A[4][2] * k3 + A[4][3] * k4 + A[4][4] * k5),
        );

        let y_new = y + step
            * (B5[0] * k1 + B5[1] * k2 + B5[2] * k3 + B5[3] * k4 + B5[4] * k5 + B5[5] * k6);
        let k7 = f(x + step, y_new);
        let err = step
            * (E[0] * k1 + E[1] * k2 + E[2] * k3 + E[3] * k4 + E[4] * k5 + E[5] * k6 + E[6] * k7);
        total += 1;

        let finite = y_new.is_finite() && err.is_finite();
        let err_norm = err.abs();
        let scale = 0.9 * (tol / err_norm).powf(0.2);
        if finite && err_norm <= tol {
            x = if last { x_end } else { x + step };
            y = y_new;
            xs.push(x);
            ys.push(y);
            accepted += 1;
            h = (size * scale.min(5.0)).max(h_min).min(h_max);
        } else {
            if size <= h_min {
                return Err(if finite {
                    OdeError::StepTooSmall { x }
                } else {
                    OdeError::NonFinite { x }
                });
            }
            rejected += 1;
            let shrink = if finite { scale.max(0.1) } else { 0.1 };
            h = (size * shrink).max(h_min);
        }
    }

    Ok(AdaptiveResult {
        xs,
        ys,
        rejected_steps: rejected,
        accepted_steps: accepted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_growth() {
        let f = |_x: f64, y: f64| y;
        let res = solve_adaptive(&f, 0.0, 1.0, 1.0, 0.1, 1e-8, 1e-10, 0.5, 10_000).unwrap();
        let exact = 1.0_f64.exp();
        let last = *res.ys.last().unwrap();
        assert!((last - exact).abs() < 1e-6, "got {last}, exact {exact}");
    }

    #[test]
    fn constant_rhs() {
        let f = |_x: f64, _y: f64| 0.0;
        let res = solve_adaptive(&f, 0.0, 42.0, 1.0, 0.1, 1e-6, 1e-10, 0.5, 1000).unwrap();
        let last = *res.ys.last().unwrap();
        assert!((last - 42.0).abs() < 1e-12);
    }

    #[test]
    fn linear_rhs() {
        let f = |_x: f64, _y: f64| 5.0;
        let res = solve_adaptive(&f, 0.0, 0.0, 2.0, 0.1, 1e-8, 1e-10, 0.5, 1000).unwrap();
        let last = *res.ys.last().unwrap();
        assert!((last - 10.0).abs() < 1e-8);
    }

    #[test]
    fn sinusoidal_rhs() {
        let f = |x: f64, _y: f64| x.cos();
        let res = solve_adaptive(
            &f,
            0.0,
            0.0,
            std::f64::consts::PI / 2.0,
            0.1,
            1e-10,
            1e-12,
            0.2,
            10_000,
        )
        .unwrap();
        let last = *res.ys.last().unwrap();
        assert!((last - 1.0).abs() < 1e-8);
    }

    #[test]
    fn exponential_decay() {
        let f = |_x: f64, y: f64| -y;
        let res = solve_adaptive(&f, 0.0, 1.0, 2.0, 0.1, 1e-8, 1e-10, 0.5, 10_000).unwrap();
        let last = *res.ys.last().unwrap();
        assert!((last - (-2.0_f64).exp()).abs() < 1e-6);
    }

    #[test]
    fn adaptive_reduces_steps_for_easy_problems() {
        let f = |_x: f64, _y: f64| 0.0;
        let res = solve_adaptive(&f, 0.0, 1.0, 10.0, 0.1, 1e-6, 1e-10, 1.0, 10_000).unwrap();
        assert!(
            res.accepted_steps < 20,
            "took {} steps for trivial problem",
            res.accepted_steps
        );
    }

    #[test]
    fn quadratic_rhs() {
        let f = |x: f64, _y: f64| 2.0 * x;
        let res = solve_adaptive(&f, 0.0, 0.0, 3.0, 0.1, 1e-10, 1e-12, 0.5, 10_000).unwrap();
        let last = *res.ys.last().unwrap();
        assert!((last - 9.0).abs() < 1e-8);
    }

    #[test]
    fn result_contains_initial_point() {
        let f = |_x: f64, y: f64| y;
        let res = solve_adaptive(&f, 0.0, 1.0, 1.0, 0.1, 1e-6, 1e-10, 0.5, 1000).unwrap();
        assert_eq!(res.xs[0], 0.0);
        assert_eq!(res.ys[0], 1.0);
    }

    #[test]
    fn tol_affects_accuracy() {
        let f = |_x: f64, y: f64| y;
        let exact = 1.0_f64.exp();
        let res_loose = solve_adaptive(&f, 0.0, 1.0, 1.0, 0.1, 1e-4, 1e-10, 0.5, 10_000).unwrap();
        let res_tight = solve_adaptive(&f, 0.0, 1.0, 1.0, 0.1, 1e-12, 1e-14, 0.5, 10_000).unwrap();
        let e_loose = (res_loose.ys.last().unwrap() - exact).abs();
        let e_tight = (res_tight.ys.last().unwrap() - exact).abs();
        assert!(
            e_tight < e_loose,
            "tight tol should be more accurate: {e_tight} vs {e_loose}"
        );
    }

    #[test]
    fn stiff_problem() {
        let f = |_x: f64, y: f64| -50.0 * y;
        let res = solve_adaptive(&f, 0.0, 1.0, 0.1, 0.001, 1e-6, 1e-8, 0.01, 100_000).unwrap();
        let last = *res.ys.last().unwrap();
        let exact = (-5.0_f64).exp();
        assert!((last - exact).abs() < 1e-4, "got {last}, exact {exact}");
    }

    #[test]
    fn negative_direction() {
        let f = |_x: f64, y: f64| y;
        let res =
            solve_adaptive(&f, 1.0, 1.0_f64.exp(), 0.0, 0.1, 1e-8, 1e-12, 0.5, 10_000).unwrap();
        let last = *res.ys.last().unwrap();
        assert!((last - 1.0).abs() < 1e-5, "got {last}");
    }
}
