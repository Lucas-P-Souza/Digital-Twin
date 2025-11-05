#pragma once
// time_integration.h
// Newmark-beta time integration and force suppliers translated from time_integration.py
// Focused on FEM core physics (no plotting, no IO). Designed for later export with pybind11.

#include <Eigen/Dense>
#include <functional>
#include <vector>
#include <tuple>

namespace digital_twin::back_end::fem {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;

// Type for a time-dependent force provider: F(t, k) -> vector of length N
// We use std::function to allow callable wrappers (lambdas, std::bind, function pointers)
using ForceProvider = std::function<VecD(double /*t*/, int /*k*/) >;

// Define parameters for Newmark integrator
struct NewmarkParams {
    double beta = 1.0/4.0; // unconditional stability for linear systems
    double gamma = 1.0/2.0;
};

// Compute the first step U1 using central differences formula in the Python code
VecD calculer_u1(const MatD &M, const MatD &C, const MatD &K,
                 const VecD &U_n, const VecD &U_nm1, double delta_t);

// Create a localized force supplier: returns a ForceProvider that places a force at node i_force
ForceProvider fournisseur_force_localisee(int N, int i_force, double F_max, double t_rise, double t_hold, double t_decay, double t0 = 0.0);

// Sum multiple providers into a single provider (returns a provider summing their outputs)
ForceProvider somme_de_forces(int N, const std::vector<ForceProvider> &providers);

// Newmark-beta integrator: integrates up to t_max with dt and returns (t_vec, U_hist, V_hist, A_hist)
// U_hist: matrix (n_nodes x n_steps), same for V_hist and A_hist
std::tuple<VecD, MatD, MatD, MatD> integrer_newmark_beta(
    const MatD &M,
    const MatD &C,
    const MatD &K,
    const ForceProvider &F,
    double dt,
    double t_max,
    const VecD *U0 = nullptr,
    const VecD *V0 = nullptr,
    const VecD *A0 = nullptr
);

// Variant that consumes a precomputed force matrix Fmat (n x n_steps)
std::tuple<VecD, MatD, MatD, MatD> integrer_newmark_beta_with_forces(
    const MatD &M,
    const MatD &C,
    const MatD &K,
    const MatD &Fmat,
    double dt
);

// Utility: compute energies over time given U and V
std::tuple<VecD, VecD, VecD> calculer_energies_dans_le_temps(const MatD &M, const MatD &K, const MatD &U, const MatD &V);

} // namespace
