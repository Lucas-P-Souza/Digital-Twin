#pragma once
// formulation.h
// C++ translation of core FEM assembly utilities from formulation.py
// - builds global M, K, C for a 1D string with non-uniform elements
// - applies Dirichlet BCs on boundaries
// - computes Rayleigh damping coefficients (alpha, beta) from modal targets
//
// Implementation notes:
// - Uses Eigen for linear algebra (Eigen::MatrixXd)
// - Designed to be efficient: minimize temporaries and copies; callers should
//   reuse matrices where possible.
// - Clear separation of responsibilities so functions can be bound via pybind11.

#include <Eigen/Dense>
#include <vector>
#include <tuple>
#include <string>
#include <utility>
#include <string>
#include <utility>

namespace digital_twin::back_end::fem {

// Small alias to keep signatures readable
using VecD = Eigen::VectorXd;
using MatD = Eigen::MatrixXd;

struct AssemblyMeta {
    std::string mode = "nonuniform";
    int n_nodes = 0;
    int n_elems = 0;
    double dx_min = 0.0;
    double dx_max = 0.0;
    double length_recon = 0.0;
    double mass_total = 0.0;
    // optional: alpha, beta and omegas can be filled by functions that compute them
    double alpha = 0.0;
    double beta = 0.0;
    VecD omegas; // angular frequencies (rad/s)
};

// Detect constrained DOFs based on M/K (Dirichlet convention used in Python code):
// A DOF i is considered constrained if its off-diagonal row/col are ~0 and
// M(i,i) and K(i,i) ~ 1.0 (this mirrors the python logic used to mark fixed BCs).
std::vector<int> detect_constrained_ddls(const MatD &M, const MatD &K, double atol = 1e-12);

// Apply fixed Dirichlet BCs in-place on a square matrix: zero rows/cols and set diag=1
void apply_fixed_bc_inplace(MatD &A);

// Apply damping BCs in-place on damping matrix C: zero rows/cols at boundaries (no diag=1)
void apply_damping_bc_inplace(MatD &C);

// Assemble global M, K, (and C optionally) from a non-uniform dx vector (dx in meters)
// - tension: scalar T (N)
// - lin_density: μ (kg/m)
// - damping modes/zetas (optional): if provided, amortissement_rayleigh will be used
// - apply_fixed_bc: if true, enforce Dirichlet BCs on M/K and edge-zero C
// Returns tuple (M, K, C)
std::tuple<MatD, MatD, MatD, AssemblyMeta> build_global_mkc_from_dxs(
    const std::vector<double> &dxs,
    double tension,
    double lin_density,
    const std::pair<int,int> *damping_modes_ref = nullptr,
    const std::pair<double,double> *damping_zetas_ref = nullptr,
    bool apply_fixed_bc = false
);

// Compute Rayleigh damping coefficients alpha, beta and the assembled C matrix.
// This follows the procedure in the Python code:
// - optionally exclude constrained DOFs, solve generalized EVP or solve M^{-1}K on free DOFs
// - find omegas, pick modes p,q and solve linear system for alpha/beta
std::tuple<double,double,MatD,VecD> amortissement_rayleigh(
    const MatD &M,
    const MatD &K,
    const std::pair<int,int> &modes_ref,
    const std::pair<double,double> &zetas_ref
);

// Build node positions from either a dx vector (mm input in Python; here we assume meters) or uniform if dxs empty
VecD build_node_positions_from_dxs_or_length(const std::vector<double> &dxs, int n_nodes, double L = 1.0);

} // namespace
