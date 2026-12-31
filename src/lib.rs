// Objectives take `&Vec<f64>`, not `&[f64]`, so every objective written for earlier versions still
// compiles.
#![allow(clippy::ptr_arg)]

pub mod genetic_algorithms_v2;
pub mod nsga3;
pub mod cma_es;

pub mod benchmark_objective_functions;
pub mod gatypes;
pub mod core;
pub mod dominance;
pub mod metrics;
pub mod checkpoint;
pub mod row_scan;
pub mod scan;
pub mod islands;
pub mod genetic_operators;

#[cfg(feature = "gpu")]
pub mod gpu_evaluator;

#[cfg(feature = "plot")]
pub mod plot;

#[cfg(feature = "recorder-abi")]
#[doc(hidden)]
pub mod recorder_abi;
