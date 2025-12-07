// modal.cpp
// Implementation of modal analysis functions paralleling modal.py semantics

#include "fem/modal.h"
#include "fem/formulation.h"
#include <Eigen/Eigenvalues>
#include <stdexcept>
#include <algorithm>
/*
 * modal.cpp
 * modal analysis helpers
 *
 * Disabled (commented-out) by request to verify it can be removed from the
 * compiled module. The code is retained for reference but not compiled.
 */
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
