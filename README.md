# numerics-ode

[![License](https://img.shields.io/badge/license-MIT-blue)] [![SuperInstance](https://img.shields.io/badge/SuperInstance-Fleet-purple)] [![GitHub](https://img.shields.io/badge/GitHub-SuperInstance-lightgrey)]

Small ODE solvers: Euler, RK4, Adams-Bashforth, Dormand-Prince (adaptive RK45) — pure Rust, no dependencies

---

## Quick Start

```bash
git clone https://github.com/SuperInstance/numerics-ode
cd numerics-ode
```

## Use

```rust
use numerics_ode::rk4;

let (_xs, ys) = rk4::solve(&|_x, y| y, 0.0, 1.0, 1.0, 100)?;
assert!((ys[100] - 1f64.exp()).abs() < 1e-8);
# Ok::<(), numerics_ode::OdeError>(())
```

Every solver returns a `Result`. A non-finite value, a tolerance that cannot be
met or a step limit that runs out is an error, not a partial answer. Systems of
equations work with Euler, RK4 and Adams-Bashforth; the adaptive solver is for
a single equation. There is no stiff solver.

## About

Part of the [SuperInstance](https://github.com/SuperInstance) fleet ecosystem — a distributed cognitive agent orchestration platform built across ARM64 and x86_64 clusters.

### Related Fleet Repos

- [⏱️ tminus-dispatcher](https://github.com/SuperInstance/tminus-dispatcher) — Temporal heartbeat for agent coordination
- [🔌 tminus-client](https://github.com/SuperInstance/tminus-client) — Client SDK + CLI
- [🌉 fleet-bridge](https://github.com/SuperInstance/fleet-bridge) — A2A dual-transport communication
- [🎼 symphony-runtime](https://github.com/SuperInstance/symphony-runtime) — Cognitive orchestration grammar
- [🧠 composite-headspace](https://github.com/SuperInstance/composite-headspace) — Dual-shell parallel reasoning
- [📡 i2i-bottle-agent](https://github.com/SuperInstance/i2i-bottle-agent) — Inter-agent bottle protocol
- [🧮 constraint-tminus-bridge](https://github.com/SuperInstance/constraint-tminus-bridge) — Constraint networks for agent alignment
- [🎻 symphony-orchestrator](https://github.com/SuperInstance/symphony-orchestrator) — Full stack orchestrator

## Installation

```toml
[dependencies]
numerics-ode = "0.2"
```

## Links

- API docs: https://docs.rs/numerics-ode
- crates.io: https://crates.io/crates/numerics-ode

## License

MIT

---

*🦀 Part of the **SuperInstance Fleet** — The crab inherits the shell. The forge shapes the steel.*
