"""Run pymoo problems with puggles, without importing pymoo."""

from ._puggles import BitBinary, Integer, Problem, Real


def from_pymoo(problem, permutation=False):
    """A ``Problem`` that evaluates a pymoo problem, one whole population at a time.

    Takes any single- or multi-objective pymoo problem with bounds and inequality constraints,
    vectorized or elementwise, with real, integer (``vtype=int``) or binary (``vtype=bool``)
    variables. ``permutation=True`` searches orders of ``0..n_var-1``, for problems that pymoo
    solves with permutation operators.

    Raises ValueError for equality constraints and for variables given by ``vars``.
    """
    import numpy as np  # here, so that `import puggles` works without it

    if getattr(problem, "n_eq_constr", 0):
        raise ValueError("puggles has no equality constraints: rewrite h(x) == 0 as abs(h(x)) - eps <= 0")
    if getattr(problem, "vars", None) is not None:
        raise ValueError("problems with `vars` are not supported: list the variables in a puggles.Problem instead")
    vtype = np.dtype(problem.vtype or float)
    if vtype.kind not in "fiub":
        raise ValueError(f"unsupported vtype {problem.vtype!r}: use float, int or bool")

    n, m, k = problem.n_var, problem.n_obj, problem.n_ieq_constr
    if vtype.kind == "b":
        types = [BitBinary()] * n
    elif permutation:
        types = [Integer(0, n - 1)] * n
    else:
        if problem.xl is None or problem.xu is None:
            raise ValueError("puggles needs bounds: give the pymoo problem xl and xu")
        low, high = (np.broadcast_to(np.asarray(b, float), n).tolist() for b in (problem.xl, problem.xu))
        if vtype.kind == "f":
            types = [Real(a, b) for a, b in zip(low, high)]
        else:
            types = [Integer(int(np.ceil(a)), int(np.floor(b))) for a, b in zip(low, high)]

    def evaluate(X):
        X = X.astype(vtype)
        if not k:
            return np.asarray(problem.evaluate(X, return_values_of=["F"]), float).reshape(len(X), m)
        F, G = problem.evaluate(X, return_values_of=["F", "G"])
        return np.column_stack([F, G]).astype(float)

    return Problem(
        n, m, types, batch_objective_function=evaluate, batch_numpy=True, number_of_constraints=k, permutation=permutation
    )
