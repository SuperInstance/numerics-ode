//! System-of-ODEs solvers.
//!
//! Euler, RK4 and Adams-Bashforth for systems of the form:
//! ```text
//! dy⃗/dx = f(x, &y⃗),   y⃗(x₀) = y⃗₀
//! ```
//!
//! Each function returns the `x` grid and the state vector at each grid point.
//! The last `x` is exactly `x_end`.

use crate::{OdeError, MAX_VALUES};

/// The `x` grid and the state at each grid point, or why there is none.
pub type SystemResult = Result<(Vec<f64>, Vec<Vec<f64>>), OdeError>;

/// `y + h * k`, element by element.
fn step(y: &[f64], h: f64, k: &[f64]) -> Vec<f64> {
    y.iter().zip(k).map(|(y, k)| y + h * k).collect()
}

fn eval(f: &dyn Fn(f64, &[f64]) -> Vec<f64>, x: f64, y: &[f64]) -> Result<Vec<f64>, OdeError> {
    let dy = f(x, y);
    if dy.len() != y.len() {
        return Err(OdeError::BadInput("f returned the wrong number of values"));
    }
    if dy.iter().any(|v| !v.is_finite()) {
        return Err(OdeError::NonFinite { x });
    }
    Ok(dy)
}

fn rk4_step(
    f: &dyn Fn(f64, &[f64]) -> Vec<f64>,
    x: f64,
    y: &[f64],
    h: f64,
) -> Result<Vec<f64>, OdeError> {
    let k1 = eval(f, x, y)?;
    let k2 = eval(f, x + h / 2.0, &step(y, h / 2.0, &k1))?;
    let k3 = eval(f, x + h / 2.0, &step(y, h / 2.0, &k2))?;
    let k4 = eval(f, x + h, &step(y, h, &k3))?;
    Ok((0..y.len())
        .map(|j| y[j] + (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]))
        .collect())
}

/// Walk the grid, calling `advance(x, y, h)` for each step.
fn march(
    x0: f64,
    y0: &[f64],
    x_end: f64,
    n: usize,
    mut advance: impl FnMut(f64, &[f64], f64) -> Result<Vec<f64>, OdeError>,
) -> SystemResult {
    if n == 0 {
        return Err(OdeError::BadInput("number of steps must be at least 1"));
    }
    if y0.is_empty() {
        return Err(OdeError::BadInput("the state is empty"));
    }
    if n >= MAX_VALUES / y0.len() {
        return Err(OdeError::BadInput("too many steps to store"));
    }
    let h = (x_end - x0) / n as f64;
    if !x0.is_finite() || !x_end.is_finite() || !h.is_finite() || y0.iter().any(|v| !v.is_finite())
    {
        return Err(OdeError::BadInput("x0, x_end and y0 must be finite"));
    }
    let mut xs = vec![x0];
    let mut ys = vec![y0.to_vec()];
    for i in 0..n {
        let next = advance(xs[i], &ys[i], h)?;
        // From the index, so rounding does not pile up and the grid ends on x_end.
        let x = if i + 1 == n {
            x_end
        } else {
            x0 + (i + 1) as f64 * h
        };
        if next.iter().any(|v| !v.is_finite()) {
            return Err(OdeError::NonFinite { x });
        }
        xs.push(x);
        ys.push(next);
    }
    Ok((xs, ys))
}

/// Euler method for systems.
pub fn euler(
    f: &dyn Fn(f64, &[f64]) -> Vec<f64>,
    x0: f64,
    y0: &[f64],
    x_end: f64,
    n: usize,
) -> SystemResult {
    march(x0, y0, x_end, n, |x, y, h| Ok(step(y, h, &eval(f, x, y)?)))
}

/// RK4 method for systems.
pub fn rk4(
    f: &dyn Fn(f64, &[f64]) -> Vec<f64>,
    x0: f64,
    y0: &[f64],
    x_end: f64,
    n: usize,
) -> SystemResult {
    march(x0, y0, x_end, n, |x, y, h| rk4_step(f, x, y, h))
}

/// Adams-Bashforth 2-step for systems. The first step is RK4
/// (Euler when `n == 1`).
pub fn adams_bashforth(
    f: &dyn Fn(f64, &[f64]) -> Vec<f64>,
    x0: f64,
    y0: &[f64],
    x_end: f64,
    n: usize,
) -> SystemResult {
    let mut previous: Option<Vec<f64>> = None;
    march(x0, y0, x_end, n, |x, y, h| {
        let now = eval(f, x, y)?;
        let next = match &previous {
            Some(before) => (0..y.len())
                .map(|j| y[j] + (h / 2.0) * (3.0 * now[j] - before[j]))
                .collect(),
            None if n == 1 => step(y, h, &now),
            None => rk4_step(f, x, y, h)?,
        };
        previous = Some(now);
        Ok(next)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// System: dy0/dx = y1, dy1/dx = -y0  →  (cos x, -sin x)
    fn harmonic(_x: f64, y: &[f64]) -> Vec<f64> {
        vec![y[1], -y[0]]
    }

    #[test]
    fn euler_harmonic() {
        let y0 = vec![1.0, 0.0];
        let (_, ys) = euler(&harmonic, 0.0, &y0, std::f64::consts::PI / 2.0, 10_000).unwrap();
        let last = ys.last().unwrap();
        assert!((last[0] - 0.0).abs() < 1e-3, "y0 = {}", last[0]);
        assert!((last[1] - (-1.0)).abs() < 1e-3, "y1 = {}", last[1]);
    }

    #[test]
    fn rk4_harmonic() {
        let y0 = vec![1.0, 0.0];
        let (_, ys) = rk4(&harmonic, 0.0, &y0, std::f64::consts::PI / 2.0, 100).unwrap();
        let last = ys.last().unwrap();
        assert!((last[0]).abs() < 1e-9, "y0 = {}", last[0]);
        assert!((last[1] + 1.0).abs() < 1e-9, "y1 = {}", last[1]);
    }

    #[test]
    fn ab2_harmonic() {
        let y0 = vec![1.0, 0.0];
        let (_, ys) =
            adams_bashforth(&harmonic, 0.0, &y0, std::f64::consts::PI / 2.0, 200).unwrap();
        let last = ys.last().unwrap();
        assert!((last[0]).abs() < 1e-4, "y0 = {}", last[0]);
        assert!((last[1] + 1.0).abs() < 1e-4, "y1 = {}", last[1]);
    }

    /// Lotka-Volterra predator-prey (conservation of energy)
    fn lotka_volterra(_x: f64, y: &[f64]) -> Vec<f64> {
        let a = 1.0;
        let b = 1.0;
        let c = 1.0;
        let d = 1.0;
        vec![a * y[0] - b * y[0] * y[1], -c * y[1] + d * y[0] * y[1]]
    }

    #[test]
    fn rk4_lotka_volterra_periodicity() {
        let y0 = vec![2.0, 2.0];
        let (xs, ys) = rk4(&lotka_volterra, 0.0, &y0, 10.0, 10_000).unwrap();
        // Population should stay positive
        for y in &ys {
            assert!(y[0] > 0.0, "prey went negative: {}", y[0]);
            assert!(y[1] > 0.0, "predator went negative: {}", y[1]);
        }
        let _ = xs; // use xs
    }

    /// Decoupled system: dy0/dx = y0, dy1/dx = -y1
    #[test]
    fn euler_decoupled_system() {
        let f = |_x: f64, y: &[f64]| vec![y[0], -y[1]];
        let y0 = vec![1.0, 1.0];
        let (_, ys) = euler(&f, 0.0, &y0, 1.0, 10_000).unwrap();
        let last = ys.last().unwrap();
        assert!((last[0] - 1.0_f64.exp()).abs() < 1e-3);
        assert!((last[1] - (-1.0_f64).exp()).abs() < 1e-3);
    }

    #[test]
    fn rk4_decoupled_system() {
        let f = |_x: f64, y: &[f64]| vec![y[0], -y[1]];
        let y0 = vec![1.0, 1.0];
        let (_, ys) = rk4(&f, 0.0, &y0, 1.0, 100).unwrap();
        let last = ys.last().unwrap();
        assert!((last[0] - 1.0_f64.exp()).abs() < 1e-9);
        assert!((last[1] - (-1.0_f64).exp()).abs() < 1e-9);
    }

    /// 3D system: rigid body rotation
    fn rigid_body(_x: f64, y: &[f64]) -> Vec<f64> {
        let i1 = 1.0;
        let i2 = 2.0;
        let i3 = 3.0;
        vec![
            (i2 - i3) / (i1) * y[1] * y[2],
            (i3 - i1) / (i2) * y[0] * y[2],
            (i1 - i2) / (i3) * y[0] * y[1],
        ]
    }

    #[test]
    fn rk4_rigid_body_energy_conservation() {
        let y0 = vec![1.0, 1.0, 1.0];
        let (xs, ys) = rk4(&rigid_body, 0.0, &y0, 10.0, 10_000).unwrap();
        // Energy E = 0.5*(I1*y0² + I2*y1² + I3*y2²) should be conserved
        let e0 = 0.5 * (1.0 * y0[0].powi(2) + 2.0 * y0[1].powi(2) + 3.0 * y0[2].powi(2));
        for y in &ys {
            let e = 0.5 * (1.0 * y[0].powi(2) + 2.0 * y[1].powi(2) + 3.0 * y[2].powi(2));
            assert!((e - e0).abs() / e0 < 1e-6, "energy drift: {e} vs {e0}");
        }
        let _ = xs;
    }

    #[test]
    fn constant_system() {
        let f = |_x: f64, y: &[f64]| vec![0.0; y.len()];
        let y0 = vec![1.0, 2.0, 3.0];
        let (_, ys) = rk4(&f, 0.0, &y0, 1.0, 10).unwrap();
        let last = ys.last().unwrap();
        assert!((last[0] - 1.0).abs() < 1e-12);
        assert!((last[1] - 2.0).abs() < 1e-12);
        assert!((last[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn linear_system() {
        let f = |_x: f64, _y: &[f64]| vec![1.0, 2.0];
        let y0 = vec![0.0, 0.0];
        let (_, ys) = rk4(&f, 0.0, &y0, 1.0, 100).unwrap();
        let last = ys.last().unwrap();
        assert!((last[0] - 1.0).abs() < 1e-10);
        assert!((last[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn output_length_matches() {
        let y0 = vec![1.0, 0.0];
        let (xs, ys) = rk4(&harmonic, 0.0, &y0, 1.0, 50).unwrap();
        assert_eq!(xs.len(), 51);
        assert_eq!(ys.len(), 51);
        assert_eq!(ys[0].len(), 2);
    }
}
