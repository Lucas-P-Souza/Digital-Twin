// modal.cpp
// Implementation of modal analysis functions paralleling modal.py semantics

#include "fem/modal.h"
#include "fem/formulation.h"
#include <Eigen/Eigenvalues>
#include <stdexcept>
#include <algorithm>
#include <cmath>

// Selective using declarations for this translation unit.
using std::vector;
using std::pair;
using std::invalid_argument;
using std::runtime_error;
using std::min;
using std::sqrt;

namespace digital_twin::back_end::fem {

vector<int> detecter_ddl_contraints_mk(const MatD &M, const MatD &K, double atol) {
    return detect_constrained_ddls(M, K, atol);
}

pair<VecD, MatD> calculer_frequences_et_modes(const MatD &M, const MatD &K, int num_modes) {
    if (M.rows() != M.cols() || K.rows() != K.cols() || M.rows() != K.rows()) {
        throw invalid_argument("M and K must be square and of same size");
    }
    int n = static_cast<int>(M.rows());
    auto constrained = detect_constrained_ddls(M, K);
    vector<int> free;
    free.reserve(n);
    vector<char> is_constrained(n, 0);
    for (int idx: constrained) if (idx >=0 && idx < n) is_constrained[idx] = 1;
    for (int i=0;i<n;++i) if (!is_constrained[i]) free.push_back(i);

    if (free.empty()) throw runtime_error("No free DOFs for modal analysis");

    // Build M_ff and K_ff
    MatD Mff(free.size(), free.size());
    MatD Kff(free.size(), free.size());
    for (int i=0;i<(int)free.size();++i) for (int j=0;j<(int)free.size();++j) {
        Mff(i,j) = M(free[i], free[j]);
        Kff(i,j) = K(free[i], free[j]);
    }

    // Solve generalized symmetric eigenproblem: Kff v = lambda Mff v
    Eigen::GeneralizedSelfAdjointEigenSolver<MatD> ges;
    ges.compute(Kff, Mff);
    if (ges.info() != Eigen::Success) {
        throw runtime_error("Generalized eigen decomposition failed");
    }

    VecD eigvals = ges.eigenvalues(); // λ = ω^2
    // ensure non-negative
    for (int i=0;i<eigvals.size();++i) if (eigvals[i] < 0) eigvals[i] = 0.0;
    VecD omegas = eigvals.cwiseSqrt();

    // Eigen returns ascending eigenvalues for this solver
    int k = min<int>(num_modes, static_cast<int>(omegas.size()));
    VecD freqs_hz = VecD::Zero(k);
    MatD modes_full = MatD::Zero(n, k);

    for (int j=0;j<k;++j) {
        // Use portable pi computation instead of relying on M_PI macro
        const double PI = std::acos(-1.0);
        freqs_hz(j) = omegas(j) / (2.0 * PI);
        // extract eigenvector for mode j (in free-space ordering)
        VecD v = ges.eigenvectors().col(j);
        // mass-normalize v: v^T Mff v = 1
        double norm = sqrt(v.transpose() * (Mff * v));
        if (norm > 0.0) v /= norm;
        // extend to full DOF vector (zeros at constrained indices)
        for (int i=0;i<(int)free.size();++i) {
            modes_full(free[i], j) = v(i);
        }
    }

    return {freqs_hz, modes_full};
}

} // namespace
