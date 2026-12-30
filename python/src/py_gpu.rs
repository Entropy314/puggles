/// Python bindings for GPU-accelerated problem evaluation via wgpu compute shaders.
///
/// Usage:
/// ```python
/// import puggles
///
/// shader = """
/// @group(0) @binding(0) var<storage, read> solutions: array<f32>;
/// @group(0) @binding(1) var<storage, read_write> objectives: array<f32>;
/// struct Params { solution_length: u32, num_objectives: u32, pop_size: u32 }
/// @group(0) @binding(2) var<uniform> params: Params;
///
/// @compute @workgroup_size(64)
/// fn main(@builtin(global_invocation_id) id: vec3<u32>) {
///     let sol_idx = id.x;
///     if sol_idx >= params.pop_size { return; }
///     let in_off  = sol_idx * params.solution_length;
///     let out_off = sol_idx * params.num_objectives;
///     var sum: f32 = 0.0;
///     for (var i: u32 = 0u; i < params.solution_length; i++) {
///         let x = solutions[in_off + i];
///         sum += x * x;
///     }
///     objectives[out_off] = sum;
/// }
/// """
///
/// problem = puggles.GpuProblem(
///     solution_length=10,
///     number_of_objectives=1,
///     solution_data_types=[puggles.Real(-5.0, 5.0)] * 10,
///     shader_wgsl=shader,
/// )
/// ga = puggles.NSGAII(problem, population_size=100, execution_mode="gpu")
/// ga.run(5000)
/// ```

use pyo3::prelude::*;
use puggles::core::EvalFn;
use puggles::gpu_evaluator::GpuEvaluator;
use std::sync::Arc;

use crate::py_problem::{build_problem, raise, ProblemStore};
use crate::py_types::parse_data_types;

/// An optimization Problem whose objective function runs on the GPU via a WGSL compute shader.
#[pyclass(name = "GpuProblem")]
pub struct PyGpuProblem {
    pub(crate) store: ProblemStore,
    pub(crate) evaluator: Arc<GpuEvaluator>,
}

#[pymethods]
impl PyGpuProblem {
    /// Create a GPU-accelerated optimization Problem.
    ///
    /// Args:
    ///     solution_length: Number of decision variables.
    ///     number_of_objectives: Number of objective functions.
    ///     solution_data_types: List of Real(...), Integer(...), or BitBinary() per variable.
    ///     shader_wgsl: WGSL compute shader implementing the objective function.
    ///                  Bindings: @binding(0) solutions (read), @binding(1) objectives (read_write),
    ///                            @binding(2) Params uniform { solution_length, num_objectives, pop_size }.
    ///                  With `number_of_constraints`, `num_objectives` is the number of values per
    ///                  solution: the objectives, then the constraints.
    ///     direction: Optional list of -1 (minimize) or 1 (maximize) per objective.
    ///     data: Optional float array bound read-only at `@binding(3)` (converted to float32), so
    ///           a shader can scan a dataset instead of baking it into the source.
    ///     partial_blocks: Switches on map-reduce mode: the shader is dispatched as this many
    ///           workgroups, each owning a block of `data` rows and writing
    ///           `partials_per_solution` partial sums per solution at
    ///           `objectives[(block * pop + solution) * partials_per_solution + j]`. The dataset is
    ///           then read once per generation instead of once per solution.
    ///     partials_per_solution: Partial sums per solution per block (map-reduce mode).
    ///     finish: `finish(sums: list[float]) -> list[float]` turns one solution's summed partials
    ///           into its objectives, then constraints (called once per solution per generation).
    ///     number_of_constraints: How many constraint values `g(x)` follow the objectives, feasible
    ///           when `<= 0`.
    ///
    /// Raises:
    ///     RuntimeError: There is no usable GPU, or the shader is invalid.
    #[new]
    #[pyo3(signature = (
        solution_length,
        number_of_objectives,
        solution_data_types,
        shader_wgsl,
        direction = None,
        data = None,
        partial_blocks = None,
        partials_per_solution = 1,
        finish = None,
        number_of_constraints = 0,
    ))]
    fn new(
        py: Python<'_>,
        solution_length: usize,
        number_of_objectives: usize,
        solution_data_types: Vec<Py<PyAny>>,
        shader_wgsl: &str,
        direction: Option<Vec<i8>>,
        data: Option<Bound<'_, PyAny>>,
        partial_blocks: Option<u32>,
        partials_per_solution: usize,
        finish: Option<Py<PyAny>>,
        number_of_constraints: usize,
    ) -> PyResult<Self> {
        let data_types = parse_data_types(py, solution_data_types)?;
        if partial_blocks.is_some() != finish.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "partial_blocks and finish go together (map-reduce mode needs both)",
            ));
        }

        // Initialise the wgpu evaluator (blocks on async GPU initialisation)
        // NumPy -> contiguous float32 (a no-op copy-wise when it already is), then read in place.
        let data32 = match &data {
            Some(d) => Some(
                py.import("numpy")?
                    .getattr("ascontiguousarray")?
                    .call1((d, "float32"))?
                    .call_method0("ravel")?
                    .extract::<numpy::PyReadonlyArray1<f32>>()?,
            ),
            None => None,
        };
        let mut gpu = GpuEvaluator::try_new_blocking(
            shader_wgsl,
            solution_length,
            number_of_objectives + number_of_constraints,
            data32.as_ref().map_or(&[][..], |a| a.as_slice().expect("contiguous")),
        )
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        if let (Some(blocks), Some(finish)) = (partial_blocks, finish) {
            gpu = gpu.with_partials(blocks, partials_per_solution, move |sums| {
                Python::attach(|py| {
                    finish
                        .call1(py, (sums.to_vec(),))
                        .and_then(|r| r.extract::<Vec<f64>>(py))
                        .unwrap_or_else(|e| raise(e))
                })
            });
        }
        let evaluator = Arc::new(gpu);
        let shader = Arc::clone(&evaluator);
        let problem = build_problem(
            solution_length,
            number_of_objectives,
            number_of_constraints,
            None,
            None,
            direction,
            data_types,
            EvalFn::batch(move |population| shader.evaluate_batch(population)),
        )?;
        // The shader needs no GIL (and `finish` takes it itself), so runs release it.
        Ok(PyGpuProblem { evaluator, store: ProblemStore { problem: Arc::new(problem), needs_gil: false } })
    }

    #[getter]
    fn solution_length(&self) -> usize {
        self.store.problem.solution_length
    }

    #[getter]
    fn number_of_objectives(&self) -> usize {
        self.store.problem.number_of_objectives
    }

    /// Constraint values that follow the objectives.
    #[getter]
    fn number_of_constraints(&self) -> usize {
        self.store.problem.number_of_constraints
    }

    /// Per-objective direction: -1 = minimize, 1 = maximize.
    #[getter]
    fn direction(&self) -> Vec<i8> {
        crate::py_problem::direction_of(&self.store.problem)
    }

    /// Per-variable `(kind, lower_bound, upper_bound)`, kind one of "real", "integer", "binary".
    #[getter]
    fn variable_types(&self) -> Vec<crate::py_problem::VariableType> {
        crate::py_problem::variable_types_of(&self.store.problem)
    }

    fn __repr__(&self) -> String {
        format!(
            "GpuProblem(solution_length={}, number_of_objectives={})",
            self.store.problem.solution_length, self.store.problem.number_of_objectives
        )
    }
}
