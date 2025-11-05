// formulation.cpp
// Implementation details for FEM assembly utilities.
// Uses Eigen for dense matrix operations. The code is written with clarity
// and performance in mind: allocate matrices once, prefer block ops, avoid
// unnecessary temporaries inside loops.

#include "fem/formulation.h"
#include <Eigen/Eigenvalues>
#include <iostream>
#include <limits>
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Selective using declarations to avoid qualifying common std symbols in this
// translation unit while keeping headers untouched.
using std::vector;
using std::pair;
using std::abs;
using std::min_element;
using std::max_element;
using std::numeric_limits;
using std::runtime_error;
using std::invalid_argument;
using std::exception;
using std::tuple;

namespace digital_twin::back_end::fem {

vector<int> detect_constrained_ddls(const MatD &M, const MatD &K, double atol) {
    const int n = static_cast<int>(M.rows());
    vector<int> constrained;
    constrained.reserve(4);
    for (int i = 0; i < n; ++i) {
        // Copy rows/cols and set diagonal to zero to inspect off-diagonals
        bool rowZero = true;
        bool colZero = true;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            if (abs(M(i,j)) > atol) { rowZero = false; break; }
            if (abs(M(j,i)) > atol) { colZero = false; break; }
        }
        if (!rowZero || !colZero) continue;
        // check K similarly
        rowZero = colZero = true;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            if (abs(K(i,j)) > atol) { rowZero = false; break; }
            if (abs(K(j,i)) > atol) { colZero = false; break; }
        }
        if (!rowZero || !colZero) continue;
        // finally check diagonals ~1.0 (as in Python convention)
        if (abs(M(i,i) - 1.0) <= 1e-9 && abs(K(i,i) - 1.0) <= 1e-9) {
            constrained.push_back(i);
        }
    }
    return constrained;
}

void apply_fixed_bc_inplace(MatD &A) {
    // Zero rows and columns at boundaries and set diagonal to 1.0 for fixed DOF
    const int n = static_cast<int>(A.rows());
    if (n == 0) return;
    A.row(0).setZero();
    A.row(n-1).setZero();
    A.col(0).setZero();
    A.col(n-1).setZero();
    A(0,0) = 1.0;
    A(n-1,n-1) = 1.0;
}

void apply_damping_bc_inplace(MatD &C) {
    // Zero rows/cols on boundaries but leave diagonals as-is (the Python code explicitly
    // zeroed edges without setting diag=1)
    const int n = static_cast<int>(C.rows());
    if (n == 0) return;
    C.row(0).setZero();
    C.row(n-1).setZero();
    C.col(0).setZero();
    C.col(n-1).setZero();
}

tuple<MatD, MatD, MatD, AssemblyMeta> build_global_mkc_from_dxs(
    const vector<double> &dxs,
    double tension,
    double lin_density,
    const pair<int,int> *damping_modes_ref,
    const pair<double,double> *damping_zetas_ref,
    bool apply_fixed_bc
) {
    // dxs: vector of element lengths in meters; n_elems = dxs.size(); n_nodes = n_elems+1
    const int n_elems = static_cast<int>(dxs.size());
    const int n_nodes = n_elems + 1;
    MatD M = MatD::Zero(n_nodes, n_nodes);
    MatD K = MatD::Zero(n_nodes, n_nodes);
    MatD C = MatD::Zero(n_nodes, n_nodes); // may be overwritten later

    // Assemble element-by-element (local 2x2 matrices) as in the Python code
    for (int e = 0; e < n_elems; ++e) {
        double dx = dxs[e];
        double mass_pref = lin_density * dx / 6.0;
        // Local mass: mass_pref * [[2,1],[1,2]]
        M(e, e)     += mass_pref * 2.0;
        M(e, e+1)   += mass_pref * 1.0;
        M(e+1, e)   += mass_pref * 1.0;
        M(e+1, e+1) += mass_pref * 2.0;
        // Local stiffness: (tension/dx) * [[1,-1],[-1,1]]
        double stiff_pref = tension / dx;
        K(e, e)     += stiff_pref * 1.0;
        K(e, e+1)   += stiff_pref * -1.0;
        K(e+1, e)   += stiff_pref * -1.0;
        K(e+1, e+1) += stiff_pref * 1.0;
    }

    AssemblyMeta meta;
    meta.n_nodes = n_nodes;
    meta.n_elems = n_elems;
    if (!dxs.empty()) {
        meta.dx_min = *min_element(dxs.begin(), dxs.end());
        meta.dx_max = *max_element(dxs.begin(), dxs.end());
        double sum = 0.0;
        for (double d: dxs) sum += d;
        meta.length_recon = sum;
        meta.mass_total = lin_density * sum;
    }

    // Rayleigh damping
    if (damping_modes_ref != nullptr && damping_zetas_ref != nullptr) {
        // If we need to apply BC to compute alpha/beta, Python code applies BC on copies
        MatD M_eval = M;
        MatD K_eval = K;
        if (apply_fixed_bc) {
            apply_fixed_bc_inplace(M_eval);
            apply_fixed_bc_inplace(K_eval);
        }
        // compute alpha,beta,C via amortissement_rayleigh
        auto [alpha, beta, C_tmp, omegas] = amortissement_rayleigh(M_eval, K_eval, *damping_modes_ref, *damping_zetas_ref);
        C = alpha * M + beta * K;
        meta.alpha = alpha;
        meta.beta = beta;
        meta.omegas = omegas;
    } else {
        C.setZero();
    }

    // Apply boundary conditions if requested
    if (apply_fixed_bc) {
        apply_fixed_bc_inplace(M);
        apply_fixed_bc_inplace(K);
        apply_damping_bc_inplace(C);
    }

    return {M, K, C, meta};
}

tuple<double,double,MatD,VecD> amortissement_rayleigh(
    const MatD &M,
    const MatD &K,
    const pair<int,int> &modes_ref,
    const pair<double,double> &zetas_ref
) {
    // Determine free DOFs by detecting constrained indices
    vector<int> constrained = detect_constrained_ddls(M, K);
    int n = static_cast<int>(M.rows());
    vector<int> free;
    free.reserve(n);
    vector<char> is_constrained(n, 0);
    for (int idx: constrained) if (idx >=0 && idx < n) is_constrained[idx] = 1;
    for (int i=0;i<n;++i) if (!is_constrained[i]) free.push_back(i);

    MatD M_eval, K_eval;
    if (!free.empty()) {
        // Build submatrices M_ff, K_ff using indexing
        M_eval = MatD(free.size(), free.size());
        K_eval = MatD(free.size(), free.size());
        for (int i = 0; i < (int)free.size(); ++i) {
            for (int j = 0; j < (int)free.size(); ++j) {
                M_eval(i,j) = M(free[i], free[j]);
                K_eval(i,j) = K(free[i], free[j]);
            }
        }
    } else {
        M_eval = M;
        K_eval = K;
    }

    // Solve generalized eigenvalue problem: K_eval v = lambda M_eval v
    // Prefer Eigen's GeneralizedSelfAdjointEigenSolver for symmetric definite M
    Eigen::GeneralizedSelfAdjointEigenSolver<MatD> ges;
    try {
        ges.compute(K_eval, M_eval);
    } catch (const exception &e) {
        // fallback: attempt to form A = M^{-1}K and use SelfAdjoint on symmetrized form
        MatD A = M_eval.ldlt().solve(K_eval);
        Eigen::SelfAdjointEigenSolver<MatD> es(A);
        if (es.info() != Eigen::Success) {
            throw runtime_error("Eigen decomposition failed in amortissement_rayleigh fallback");
        }
        VecD eigvals = es.eigenvalues();
        VecD omegas = eigvals.cwiseMax(0.0).cwiseSqrt();
        // Default alpha/beta solve using modes_ref - but this fallback route is unlikely
        double alpha = 0.0, beta = 0.0;
        MatD C = MatD::Zero(M.rows(), M.cols());
        return {alpha, beta, C, omegas};
    }

    if (ges.info() != Eigen::Success) {
        throw runtime_error("Generalized EVP failed in amortissement_rayleigh");
    }
    VecD eigvals = ges.eigenvalues(); // lambda = omega^2
    // ensure non-negative
    for (int i = 0; i < eigvals.size(); ++i) if (eigvals[i] < 0) eigvals[i] = 0.0;
    VecD omegas = eigvals.cwiseSqrt();

    // sort ascending (Eigen already returns ascending for self-adjoint solver)
    // choose modes p,q
    int p = modes_ref.first;
    int q = modes_ref.second;
    if (p < 0 || q < 0 || p >= omegas.size() || q >= omegas.size() || p == q) {
        throw invalid_argument("Invalid damping modes reference indices");
    }
    double omega_p = omegas[p];
    double omega_q = omegas[q];
    double zeta_p = zetas_ref.first;
    double zeta_q = zetas_ref.second;

    if (omega_p <= 0.0 || omega_q <= 0.0) {
        throw runtime_error("Reference mode frequency <= 0 in amortissement_rayleigh");
    }

    // Solve linear system for alpha and beta:
    // [1/omega_p   omega_p] [alpha] = [2 zeta_p]
    // [1/omega_q   omega_q] [beta ]   [2 zeta_q]
    Eigen::Matrix2d A;
    A(0,0) = 1.0/omega_p; A(0,1) = omega_p;
    A(1,0) = 1.0/omega_q; A(1,1) = omega_q;
    Eigen::Vector2d b;
    b(0) = 2.0 * zeta_p;
    b(1) = 2.0 * zeta_q;

    Eigen::Vector2d sol;
    if (abs(A.determinant()) > numeric_limits<double>::epsilon()) {
        sol = A.lu().solve(b);
    } else {
        // fallback stable computation similar to Python
        double denom = (omega_p*omega_p - omega_q*omega_q);
            if (abs(denom) < 1e-16) {
            throw runtime_error("Singular system for alpha/beta computation in amortissement_rayleigh");
        }
        double beta_lin = 2.0 * (zeta_p * omega_p - zeta_q * omega_q) / denom;
        double alpha_lin = 2.0 * zeta_p * omega_p - beta_lin * (omega_p*omega_p);
        sol(0) = alpha_lin; sol(1) = beta_lin;
    }

    double alpha = sol(0);
    double beta = sol(1);

    MatD C = alpha * M + beta * K;
    return {alpha, beta, C, omegas};
}

VecD build_node_positions_from_dxs_or_length(const vector<double> &dxs, int n_nodes, double L) {
    if (!dxs.empty() && static_cast<int>(dxs.size()) == n_nodes - 1) {
        VecD x(n_nodes);
        x(0) = 0.0;
        double acc = 0.0;
        for (int i = 0; i < (int)dxs.size(); ++i) {
            acc += dxs[i];
            x(i+1) = acc;
        }
        return x;
    }
    // fallback: uniform on [0,L]
    VecD x = VecD::LinSpaced(n_nodes, 0.0, L);
    return x;
}

}
