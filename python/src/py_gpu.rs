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
use puggles::core::{EvalFn, Problem};
use puggles::gpu_evaluator::GpuEvaluator;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::py_problem::ProblemStore;
use crate::py_types::parse_data_types;

static GPU_ID_COUNTER: AtomicU64 = AtomicU64::new(1_000_000);

/// Shared GPU evaluator stored globally so the batch trampoline can access it.
fn gpu_evaluator_store() -> &'static Mutex<Option<Arc<GpuEvaluator>>> {
    static INSTANCE: OnceLock<Mutex<Option<Arc<GpuEvaluator>>>> = OnceLock::new();
    INSTANCE.get_or_init(|| Mutex::new(None))
}

/// Make `evaluator` the one the trampoline uses — each run activates its own problem's shader,
/// so several GpuProblems in one process don't evaluate with whichever was created last.
pub(crate) fn set_active_gpu_evaluator(evaluator: Arc<GpuEvaluator>) {
    *gpu_evaluator_store().lock().unwrap_or_else(|e| e.into_inner()) = Some(evaluator);
}

/// Batch trampoline (Rust function pointer) for GPU evaluation.
fn gpu_batch_trampoline(inputs: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let guard = gpu_evaluator_store().lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .expect("GpuEvaluator not initialised — create GpuProblem before calling run()")
        .evaluate_batch(inputs)
}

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
    ///           into its objectives (called once per solution per generation).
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
            number_of_objectives,
            data32.as_ref().map_or(&[][..], |a| a.as_slice().expect("contiguous")),
        )
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        if let (Some(blocks), Some(finish)) = (partial_blocks, finish) {
            gpu = gpu.with_partials(blocks, partials_per_solution, move |sums| {
                Python::attach(|py| {
                    finish
                        .call1(py, (sums.to_vec(),))
                        .and_then(|r| r.extract::<Vec<f64>>(py))
                        .expect("finish(sums) must return a list of floats")
                })
            });
        }
        let evaluator = Arc::new(gpu);
        set_active_gpu_evaluator(Arc::clone(&evaluator));

        // Placeholder single-eval function — never called; GPU uses the batch trampoline.
        fn placeholder(_: &Vec<f64>) -> Vec<f64> { Vec::new() }

        let mut problem = Problem::try_new(
            solution_length,
            number_of_objectives,
            None,
            None,
            direction,
            data_types,
            placeholder,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        problem.eval_fn = EvalFn::Batch(gpu_batch_trampoline);

        let problem_id = GPU_ID_COUNTER.fetch_add(1, Ordering::Relaxed);

        Ok(PyGpuProblem {
            evaluator,
            store: ProblemStore {
                problem: Arc::new(problem),
                problem_id,
                uses_python_callable: false,
                // GPU trampoline is Rust-native; GIL release is safe in PyNSGAII::run
                uses_batch_callable: false,
                cfunc: None,
            },
        })
    }

    #[getter]
    fn solution_length(&self) -> usize {
        self.store.problem.solution_length
    }

    #[getter]
    fn number_of_objectives(&self) -> usize {
        self.store.problem.number_of_objectives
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
