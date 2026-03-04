#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "Tacho.hpp"
#include "Tacho_CrsMatrixBase.hpp"
#include "Tacho_Driver.hpp"

namespace py = pybind11;

namespace {

struct KokkosGuard {
  KokkosGuard() {
    if (!Kokkos::is_initialized()) {
      int argc = 0;
      char **argv = nullptr;
      Kokkos::initialize(argc, argv);
    }
  }
  ~KokkosGuard() {
    // Keep Kokkos alive for the process lifetime.
  }
};

class PfaffianSolver {
 public:
  using host_device_type = typename Tacho::UseThisDevice<Kokkos::DefaultHostExecutionSpace>::type;
  using driver_type = Tacho::Driver<double, host_device_type>;
  using size_type = Tacho::size_type;
  using ordinal_type = Tacho::ordinal_type;

  using size_type_array = typename driver_type::size_type_array;
  using ordinal_type_array = typename driver_type::ordinal_type_array;
  using value_type_array = typename driver_type::value_type_array;
  using value_type_matrix = typename driver_type::value_type_matrix;

  PfaffianSolver() : guard_() {
    solver_.setSolutionMethod(5);  // SkewLDL
  }

  void set_options(int dofs_per_node,
                   int max_weight,
                   int small_problem_thres,
                   bool scale_mat,
                   bool verbose) {
    if (verbose) solver_.setVerbose(true);
    dofs_per_node_ = dofs_per_node;
    max_weight_ = max_weight;
    scale_mat_ = scale_mat;
    solver_.setSmallProblemThresholdsize(small_problem_thres);
  }

  void setup(py::array_t<long long, py::array::c_style | py::array::forcecast> indptr,
             py::array_t<int, py::array::c_style | py::array::forcecast> indices,
             py::array_t<double, py::array::c_style | py::array::forcecast> data,
             int n) {
    auto indptr_buf = indptr.request();
    auto indices_buf = indices.request();
    auto data_buf = data.request();

    if (indptr_buf.ndim != 1 || indices_buf.ndim != 1 || data_buf.ndim != 1) {
      throw std::runtime_error("CSR arrays must be 1D");
    }

    const size_t nnz = static_cast<size_t>(data_buf.size);

    ap_ = size_type_array("ap", indptr_buf.size);
    aj_ = ordinal_type_array("aj", indices_buf.size);
    ax_ = value_type_array("ax", nnz);

    auto ap_h = Kokkos::create_mirror_view(ap_);
    auto aj_h = Kokkos::create_mirror_view(aj_);
    auto ax_h = Kokkos::create_mirror_view(ax_);

    auto *ap_ptr = static_cast<long long *>(indptr_buf.ptr);
    auto *aj_ptr = static_cast<int *>(indices_buf.ptr);
    auto *ax_ptr = static_cast<double *>(data_buf.ptr);

    for (ssize_t i = 0; i < indptr_buf.size; ++i) ap_h(i) = static_cast<size_type>(ap_ptr[i]);
    for (ssize_t i = 0; i < indices_buf.size; ++i) aj_h(i) = static_cast<ordinal_type>(aj_ptr[i]);
    for (size_t i = 0; i < nnz; ++i) ax_h(i) = ax_ptr[i];

    Kokkos::deep_copy(ap_, ap_h);
    Kokkos::deep_copy(aj_, aj_h);
    Kokkos::deep_copy(ax_, ax_h);

    if (dofs_per_node_ > 1) {
      if (max_weight_ > 0) {
        solver_.analyze(n, dofs_per_node_, ap_, aj_, ax_, max_weight_, scale_mat_, false);
      } else {
        solver_.analyze(n, dofs_per_node_, ap_, aj_, max_weight_, false);
      }
    } else {
      solver_.analyze(n, ap_, aj_, false);
    }

    solver_.initialize();
  }

  void factor(py::array_t<double, py::array::c_style | py::array::forcecast> data) {
    auto data_buf = data.request();
    if (data_buf.ndim != 1) throw std::runtime_error("data must be 1D");
    if (static_cast<size_t>(data_buf.size) != ax_.extent(0)) {
      throw std::runtime_error("data size does not match nnz");
    }

    auto *ax_ptr = static_cast<double *>(data_buf.ptr);
    auto ax_h = Kokkos::create_mirror_view(ax_);
    for (ssize_t i = 0; i < data_buf.size; ++i) ax_h(i) = ax_ptr[i];
    Kokkos::deep_copy(ax_, ax_h);

    solver_.factorize(ax_);
  }

  py::array_t<double> solve(py::array_t<double, py::array::c_style | py::array::forcecast> b) {
    auto b_buf = b.request();
    if (b_buf.ndim != 1) throw std::runtime_error("b must be 1D");
    const size_t n = static_cast<size_t>(b_buf.size);
    if (n == 0) throw std::runtime_error("b is empty");

    value_type_matrix b_view("b", n, 1);
    value_type_matrix x_view("x", n, 1);
    value_type_matrix t_view("t", n, 1);

    auto b_h = Kokkos::create_mirror_view(b_view);
    auto *b_ptr = static_cast<double *>(b_buf.ptr);
    for (size_t i = 0; i < n; ++i) b_h(i, 0) = b_ptr[i];
    Kokkos::deep_copy(b_view, b_h);

    solver_.solve(x_view, b_view, t_view);

    auto x_h = Kokkos::create_mirror_view(x_view);
    Kokkos::deep_copy(x_h, x_view);

    py::array_t<double> out(n);
    auto out_buf = out.request();
    auto *out_ptr = static_cast<double *>(out_buf.ptr);
    for (size_t i = 0; i < n; ++i) out_ptr[i] = x_h(i, 0);
    return out;
  }

  int pfaffian() {
    return solver_.pfaffian();
  }

 private:
  KokkosGuard guard_;
  driver_type solver_;

  int dofs_per_node_ = 2;
  int max_weight_ = 4;
  bool scale_mat_ = false;

  size_type_array ap_;
  ordinal_type_array aj_;
  value_type_array ax_;
};

}  // namespace

PYBIND11_MODULE(_tacho, m) {
  m.doc() = "Minimal Tacho SkewLDL Pfaffian sign wrapper";

  py::class_<PfaffianSolver>(m, "PfaffianSolver")
      .def(py::init<>())
      .def("set_options", &PfaffianSolver::set_options,
           py::arg("dofs_per_node") = 2,
           py::arg("max_weight") = 4,
           py::arg("small_problem_thres") = 200,
           py::arg("scale_mat") = false,
           py::arg("verbose") = false)
      .def("setup", &PfaffianSolver::setup,
           py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("n"))
      .def("factor", &PfaffianSolver::factor, py::arg("data"))
      .def("solve", &PfaffianSolver::solve, py::arg("b"))
      .def("pfaffian", &PfaffianSolver::pfaffian);
}
