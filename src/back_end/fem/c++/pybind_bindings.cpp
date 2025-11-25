// pybind_bindings.cpp
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include "fem/time_integration.h"
#include <utility>

namespace py = pybind11;
using namespace digital_twin::back_end::fem;

PYBIND11_MODULE(dt_timeint, m) {
    m.doc() = "Time integration bindings for digital_twin (Newmark)";

    m.def("integrer_newmark_beta_with_forces",
        [](const Eigen::MatrixXd &M, const Eigen::MatrixXd &C, const Eigen::MatrixXd &K, const Eigen::MatrixXd &Fmat, double dt) {
            // Debug: print shapes to help diagnose crashes during integration
            try {
                py::print("[DEBUG] integrer_newmark_beta_with_forces called: n=", M.rows(), "n_steps=", Fmat.cols(), "dt=", dt);
            } catch (...) {}
            auto res = integrer_newmark_beta_with_forces(M, C, K, Fmat, dt);
            // return tuple of numpy arrays
            return py::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res), std::get<3>(res));
        },
        py::arg("M"), py::arg("C"), py::arg("K"), py::arg("Fmat"), py::arg("dt")
    );

    m.def("calculer_energies_dans_le_temps",
        [](const Eigen::MatrixXd &M, const Eigen::MatrixXd &K, const Eigen::MatrixXd &U, const Eigen::MatrixXd &V) {
            auto tup = calculer_energies_dans_le_temps(M, K, U, V);
            return py::make_tuple(std::get<0>(tup), std::get<1>(tup), std::get<2>(tup));
        },
        py::arg("M"), py::arg("K"), py::arg("U"), py::arg("V")
    );

    // Variant that accepts initial conditions U0, V0 (full-size vectors) and
    // integrates a precomputed force matrix Fmat. This is useful for
    // per-segment integration where continuity must be preserved across calls.
    m.def("integrer_newmark_beta_with_forces_ic",
        [](const Eigen::MatrixXd &M, const Eigen::MatrixXd &C, const Eigen::MatrixXd &K,
           Eigen::MatrixXd Fmat, double dt, const Eigen::VectorXd &U0, const Eigen::VectorXd &V0) {
            // Build a ForceProvider that returns the k-th column of Fmat for index k
            using digital_twin::back_end::fem::ForceProvider;
            // Move Fmat into the closure to take ownership of the underlying
            // storage without an extra copy. Compute the number of columns
            // before moving so we can set t_max outside the lambda.
            int ncols = static_cast<int>(Fmat.cols());
            try {
                py::print("[DEBUG] integrer_newmark_beta_with_forces_ic called: n=", M.rows(), "n_steps=", ncols, "U0.size=", U0.size());
            } catch (...) {}
            ForceProvider F = [Fmat_closure = std::move(Fmat)](double /*t*/, int k) -> Eigen::VectorXd {
                int kk = k;
                if (kk < 0) kk = 0;
                const int cols = static_cast<int>(Fmat_closure.cols());
                if (kk >= cols) kk = cols - 1;
                return Fmat_closure.col(kk);
            };
            double t_max = dt * (ncols - 1);

            // Defensive copies of initial conditions: ensure the integrator
            // receives pointers to storage that will remain valid for the
            // duration of the call.
            Eigen::VectorXd U0_copy = U0;
            Eigen::VectorXd V0_copy = V0;

            auto res = digital_twin::back_end::fem::integrer_newmark_beta(M, C, K, F, dt, t_max, &U0_copy, &V0_copy, nullptr);
            return py::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res), std::get<3>(res));
        },
        py::arg("M"), py::arg("C"), py::arg("K"), py::arg("Fmat"), py::arg("dt"), py::arg("U0"), py::arg("V0")
    );
}
