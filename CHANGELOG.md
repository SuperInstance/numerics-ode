# Changelog

## 0.2.0

- Every solver returns `Result<_, OdeError>` (breaking). Zero or too many steps,
  non-finite input or values are errors instead of panics or NaN output.
- Adaptive solver: no longer steps past `x_end` (it could, then step back);
  running out of steps or missing the tolerance at `h_min` is an error.
- Fixed-step grids end exactly on `x_end`.
- Licence is MIT, matching the LICENSE file.
