import numpy as np

try:
    from . import _tacho as _tacho_ext
except Exception as exc:  # pragma: no cover - build-time import
    _tacho_ext = None
    _import_error = exc


def _require_ext():
    if _tacho_ext is None:
        raise ImportError(
            "pysparsepfaff._tacho extension is not available. "
            "Build the extension against Trilinos/Tacho first."
        ) from _import_error


class PfaffianSolver:
    """Sparse Pfaffian factorization and solve wrapper over Tacho.

    This class factors a real skew-symmetric sparse matrix in CSR form and
    exposes two operations that reuse the same factorization: computing the
    Pfaffian sign and solving linear systems with the factored matrix.

    Typical usage:
    1) Call `setup_csr` with CSR arrays and matrix size.
    2) Call `factor_csr` with the (real) CSR data array.
    3) Call `pfaffian_sign` or `solve` as needed.

    Notes:
    - Inputs are converted to float64 and integer index types (int64 indptr,
        int32 indices). The solver expects a square matrix.
    - The extension module `pysparsepfaff._tacho` must be built and available.
    - `solve` accepts a 1D right-hand side and returns a float64 solution.
    """
    def __init__(
        self,
        dofs_per_node=2,
        max_weight=4,
        small_problem_thres=200,
        scale_mat=False,
        verbose=False,
    ):
        _require_ext()
        self._solver = _tacho_ext.PfaffianSolver()
        self._solver.set_options(
            dofs_per_node=dofs_per_node,
            max_weight=max_weight,
            small_problem_thres=small_problem_thres,
            scale_mat=scale_mat,
            verbose=verbose,
        )

    def setup_csr(self, indptr, indices, data, n):
        indptr = np.asarray(indptr, dtype=np.int64)
        indices = np.asarray(indices, dtype=np.int32)
        data = np.asarray(data, dtype=np.float64)
        self._solver.setup(indptr, indices, data, int(n))

    def factor_csr(self, data):
        data = np.asarray(data, dtype=np.float64)
        self._solver.factor(data)

    def pfaffian_sign(self):
        return int(self._solver.pfaffian())

    def solve(self, b):
        """Solve Ax=b using the factorization. b must be 1D."""
        b = np.asarray(b, dtype=np.float64)
        if b.ndim != 1:
            raise ValueError("b must be 1D")
        return np.asarray(self._solver.solve(b), dtype=np.float64)


def pfaffian_sign(A, **opts):
    """Compute Pfaffian sign for a real skew-symmetric sparse matrix.

    Parameters
    - A: scipy.sparse.csr_matrix
    - opts: forwarded to PfaffianSolver
    """
    try:
        import scipy.sparse as sp
    except Exception as exc:
        raise ImportError("scipy is required for pfaffian_sign") from exc

    if not sp.isspmatrix_csr(A):
        A = A.tocsr()

    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square")

    solver = PfaffianSolver(**opts)
    solver.setup_csr(A.indptr, A.indices, A.data, A.shape[0])
    solver.factor_csr(A.data)
    return solver.pfaffian_sign()


def solve_linear_system(A, b, **opts):
    """Solve Ax=b using the same factorization path as Pfaffian."""
    try:
        import scipy.sparse as sp
    except Exception as exc:
        raise ImportError("scipy is required for solve_linear_system") from exc

    if not sp.isspmatrix_csr(A):
        A = A.tocsr()

    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square")

    solver = PfaffianSolver(**opts)
    solver.setup_csr(A.indptr, A.indices, A.data, A.shape[0])
    solver.factor_csr(A.data)
    return solver.solve(b)
