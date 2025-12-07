// pybind_bindings.cpp
// Python bindings for the C++ Newmark time-integration routines used by
// the digital_twin project. This module exposes a small, focused API so
// Python code can delegate heavy numerical work to optimized C++ routines.
//
// Exposed functions (Python names):
//  - integrer_newmark_beta_with_forces(M, C, K, Fmat, dt)
//      * M, C, K : square Eigen matrices (mass, damping, stiffness)
//      * Fmat    : matrix whose columns are the force vector at each timestep
//      * dt      : timestep scalar
//      Returns: tuple (t, U, V, A) where each element is converted to numpy
//      arrays (times, displacements, velocities, accelerations).
//
//  - integrer_newmark_beta_with_forces_ic(M, C, K, Fmat, dt, U0, V0)
//      * Same as above, but accepts full-size initial condition vectors U0, V0
//      * Fmat is moved into the closure to avoid an extra copy; the closure
//        returns the k-th column for the integrator's force callback.
//
//  - calculer_energies_dans_le_temps(M, K, U, V)
//      * Compute kinetic/potential/total energies from M, K, and solution U, V.
//
// Implementation notes:
//  - pybind11's Eigen support is used to transparently convert between
//    Eigen types and numpy arrays.
//  - The binding wrappers perform minimal work: they prepare arguments and
//    call the underlying C++ functions declared in `fem/time_integration.h`.
//  - Initial-condition vectors are copied before passing pointers to C++ to
//    guarantee the lifetime of the storage during the call.

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include "fem/time_integration.h"
#include <utility>

namespace py = pybind11;
using namespace digital_twin::back_end::fem;

PYBIND11_MODULE(dt_timeint, m) {
    m.doc() = "Time integration bindings for digital_twin (Newmark)";

    // Integrate a precomputed force matrix Fmat using the Newmark integrator.
    // Input shapes: M/C/K are (n,n), Fmat is (n, n_steps).
    m.def("integrer_newmark_beta_with_forces",
        [](const Eigen::MatrixXd &M, const Eigen::MatrixXd &C, const Eigen::MatrixXd &K, const Eigen::MatrixXd &Fmat, double dt) {
            auto res = integrer_newmark_beta_with_forces(M, C, K, Fmat, dt);
            return py::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res), std::get<3>(res));
        },
        py::arg("M"), py::arg("C"), py::arg("K"), py::arg("Fmat"), py::arg("dt")
    );

    // Compute energies (kinetic/potential/total) from solution matrices U and V.
    m.def("calculer_energies_dans_le_temps",
        [](const Eigen::MatrixXd &M, const Eigen::MatrixXd &K, const Eigen::MatrixXd &U, const Eigen::MatrixXd &V) {
            auto tup = calculer_energies_dans_le_temps(M, K, U, V);
            return py::make_tuple(std::get<0>(tup), std::get<1>(tup), std::get<2>(tup));
        },
        py::arg("M"), py::arg("K"), py::arg("U"), py::arg("V")
    );

    // Variant that accepts initial conditions (U0, V0) and a precomputed
    // force matrix Fmat. We move Fmat into the lambda to avoid a second copy
    // of the force data; the returned ForceProvider returns the k-th column
    // for each timestep index requested by the integrator.
    m.def("integrer_newmark_beta_with_forces_ic",
        [](const Eigen::MatrixXd &M, const Eigen::MatrixXd &C, const Eigen::MatrixXd &K,
           Eigen::MatrixXd Fmat, double dt, const Eigen::VectorXd &U0, const Eigen::VectorXd &V0) {
            using digital_twin::back_end::fem::ForceProvider;
            int ncols = static_cast<int>(Fmat.cols());

            ForceProvider F = [Fmat_closure = std::move(Fmat)](double /*t*/, int k) -> Eigen::VectorXd {
                int kk = k;
                if (kk < 0) kk = 0;
                const int cols = static_cast<int>(Fmat_closure.cols());
                if (kk >= cols) kk = cols - 1;
                return Fmat_closure.col(kk);
            };

            double t_max = dt * (ncols - 1);

            // Make defensive copies of initial condition vectors to ensure
            // the C++ integrator receives stable pointers for the call.
            Eigen::VectorXd U0_copy = U0;
            Eigen::VectorXd V0_copy = V0;

            auto res = digital_twin::back_end::fem::integrer_newmark_beta(M, C, K, F, dt, t_max, &U0_copy, &V0_copy, nullptr);
            return py::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res), std::get<3>(res));
        },
        py::arg("M"), py::arg("C"), py::arg("K"), py::arg("Fmat"), py::arg("dt"), py::arg("U0"), py::arg("V0")
    );
}
