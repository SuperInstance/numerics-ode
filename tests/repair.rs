use numerics_ode::dormand_prince::solve_adaptive;

#[test]
fn never_steps_past_the_end() {
    let r = solve_adaptive(&|_, y| y, 0.0, 1.0, 1.05, 0.1, 1.0, 0.1, 0.1, 1000).unwrap();
    assert!(r.xs.iter().all(|&x| x <= 1.05), "{:?}", r.xs);
    assert!(r.xs.windows(2).all(|w| w[1] > w[0]));
    assert_eq!(*r.xs.last().unwrap(), 1.05);
}

#[test]
fn a_right_hand_side_that_is_nan_is_an_error() {
    let r = solve_adaptive(&|_, _| f64::NAN, 0.0, 1.0, 1.0, 0.1, 1e-6, 1e-3, 0.5, 1000);
    let text = format!("{r:?}");
    assert!(text.starts_with("Err"), "{text}");
}

#[test]
fn running_out_of_steps_is_an_error() {
    let r = solve_adaptive(&|_, y| y, 0.0, 1.0, 100.0, 0.1, 1e-9, 0.0, 0.5, 5);
    let text = format!("{r:?}");
    assert!(text.starts_with("Err"), "{text}");
}

#[test]
fn a_tolerance_it_cannot_meet_is_an_error() {
    let r = solve_adaptive(
        &|_, y| 50.0 * y,
        0.0,
        1.0,
        1.0,
        0.25,
        1e-12,
        0.25,
        0.25,
        1000,
    );
    let text = format!("{r:?}");
    assert!(text.starts_with("Err"), "{text}");
}
