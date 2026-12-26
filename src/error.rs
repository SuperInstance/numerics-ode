use std::fmt;

/// Why a solve did not produce an answer.
#[derive(Debug, Clone, PartialEq)]
pub enum OdeError {
    /// An argument is missing, non-finite or out of range.
    BadInput(&'static str),
    /// The right-hand side or the solution stopped being finite at this `x`.
    NonFinite { x: f64 },
    /// The adaptive solver used all its step attempts; it got as far as this `x`.
    MaxSteps { x: f64 },
    /// The tolerance could not be met with a step of at least `h_min` at this `x`.
    StepTooSmall { x: f64 },
}

impl fmt::Display for OdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OdeError::BadInput(why) => write!(f, "bad input: {why}"),
            OdeError::NonFinite { x } => write!(f, "non-finite value at x = {x}"),
            OdeError::MaxSteps { x } => write!(f, "step limit reached at x = {x}"),
            OdeError::StepTooSmall { x } => {
                write!(f, "tolerance not met at the smallest step, x = {x}")
            }
        }
    }
}

impl std::error::Error for OdeError {}
