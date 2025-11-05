// time_integration.cpp
// Implementation of Newmark integrator and force suppliers. The design mirrors the
// Python module's semantics closely but is idiomatic C++ with Eigen.

#include "fem/time_integration.h"
#include "fem/formulation.h"
#include <stdexcept>
#include <cmath>

// Allow a few commonly-used std symbols unqualified in this .cpp only.
using std::invalid_argument;
using std::runtime_error;
using std::vector;
using std::tuple;
using std::floor;

namespace digital_twin::back_end::fem {

VecD calculer_u1(const MatD &M, const MatD &C, const MatD &K,
                 const VecD &U_n, const VecD &U_nm1, double delta_t) {
    // Validate shapes
    if (M.rows() != M.cols() || C.rows() != C.cols() || K.rows() != K.cols())
        throw invalid_argument("M, C, K must be square matrices");
    if (!(M.rows() == C.rows() && M.rows() == K.rows()))
        throw invalid_argument("M, C, K must have same dimensions");
    int n = static_cast<int>(M.rows());
    if (U_n.size() != n || U_nm1.size() != n) throw invalid_argument("U vectors incompatible with matrix size");
    if (delta_t <= 0.0) throw invalid_argument("delta_t must be > 0");

    double dt = delta_t;
    double inv_dt2 = 1.0 / (dt * dt);
    double inv_2dt = 1.0 / (2.0 * dt);

    // A = M / dt^2 + C / (2 dt) + K
    MatD A = M * inv_dt2 + C * inv_2dt + K;
    VecD rhs = (2.0 * M * inv_dt2) * U_n - ((M * inv_dt2) - (C * inv_2dt)) * U_nm1;

    // Solve A U1 = rhs
    Eigen::ColPivHouseholderQR<MatD> solver;
    solver.compute(A);
    if (solver.info() != Eigen::Success) throw runtime_error("Decomposition failed in calculer_u1");
    VecD U1 = solver.solve(rhs);
    return U1;
}

ForceProvider fournisseur_force_localisee(int N, int i_force, double F_max, double t_rise, double t_hold, double t_decay, double t0) {
    // Return a lambda capturing parameters. The lambda will allocate a VecD sized N each call.
    // For high performance the caller can wrap this provider to reuse buffers.
    return [=](double t, int /*k*/) -> VecD {
        VecD f = VecD::Zero(N);
        double tr = t - t0;
        double t1 = t_rise;
        double t2 = t_rise + t_hold;
        double t3 = t_rise + t_hold + t_decay;
        auto amp = [&](double tt) {
            if (tt < 0.0) return 0.0;
            if (t1 > 0.0 && tt < t1) return F_max * (tt / t1);
            if (t1 == 0.0 && tt < t2) return F_max;
            if (tt < t2) return F_max;
            if (tt < t3 && t_decay > 0.0) return F_max * (1.0 - (tt - t2) / t_decay);
            return 0.0;
        };
        double a = amp(tr);
        if (i_force >=0 && i_force < N) f[i_force] = a;
        return f;
    };
}

ForceProvider somme_de_forces(int N, const vector<ForceProvider> &providers) {
    return [=](double t, int k) -> VecD {
        VecD out = VecD::Zero(N);
        for (const auto &p : providers) {
            if (!p) continue;
            VecD vec = p(t, k);
            if (vec.size() == N) out += vec;
            // else ignore, mirrors Python safety
        }
        return out;
    };
}

tuple<VecD, MatD, MatD, MatD> integrer_newmark_beta(
    const MatD &M,
    const MatD &C,
    const MatD &K,
    const ForceProvider &F,
    double dt,
    double t_max,
    const VecD *U0_ptr,
    const VecD *V0_ptr,
    const VecD *A0_ptr
) {
    if (dt <= 0.0 || t_max <= 0.0) throw invalid_argument("dt and t_max must be > 0");
    if (M.rows() != M.cols() || M.rows() != C.rows() || M.rows() != K.rows()) throw invalid_argument("M,C,K must be same square size");
    int n = static_cast<int>(M.rows());
    int n_steps = static_cast<int>(floor(t_max / dt)) + 1;
    VecD t = VecD::LinSpaced(n_steps, 0.0, dt * (n_steps - 1));

    // Detect constrained DOFs
    auto constrained = digital_twin::back_end::fem::detect_constrained_ddls(M, K);
    vector<char> is_constrained(n, 0);
    for (int idx : constrained) if (idx>=0 && idx<n) is_constrained[idx]=1;
    vector<int> free;
    for (int i=0;i<n;++i) if (!is_constrained[i]) free.push_back(i);
    if (free.empty()) throw runtime_error("No free DOFs for integration");

    MatD Mff(free.size(), free.size());
    MatD Kff(free.size(), free.size());
    MatD Cff(free.size(), free.size());
    for (int i=0;i<(int)free.size();++i) for (int j=0;j<(int)free.size();++j) {
        Mff(i,j) = M(free[i], free[j]);
        Kff(i,j) = K(free[i], free[j]);
        Cff(i,j) = C(free[i], free[j]);
    }

    // Initial conditions (full vectors)
    VecD U0 = (U0_ptr ? *U0_ptr : VecD::Zero(n));
    VecD V0 = (V0_ptr ? *V0_ptr : VecD::Zero(n));
    // Build a full-size initial acceleration vector A0_full (size n).
    // If the caller provided A0_ptr it should already be full-size. Otherwise
    // compute A0 on the free DOFs and embed into a full vector (zeros for constrained DOFs).
    VecD A0_full = VecD::Zero(n);
    if (A0_ptr) {
        if (A0_ptr->size() != n) throw invalid_argument("A0 must have same size as M");
        A0_full = *A0_ptr;
    } else {
        // compute A0_free = Mff^{-1} (F(0)_f - Cff V0_f - Kff U0_f)
        VecD F0_full = F ? F(0.0, 0) : VecD::Zero(n);
        VecD F0f(static_cast<int>(free.size()));
        for (int i = 0; i < (int)free.size(); ++i) F0f(i) = F0_full(free[i]);
        VecD U0f(static_cast<int>(free.size())); VecD V0f(static_cast<int>(free.size()));
        for (int i = 0; i < (int)free.size(); ++i) { U0f(i) = U0(free[i]); V0f(i) = V0(free[i]); }
        VecD A0f = Mff.ldlt().solve(F0f - Cff * V0f - Kff * U0f);
        // embed into full vector
        for (int i = 0; i < (int)free.size(); ++i) A0_full(free[i]) = A0f(i);
    }

    // Newmark constants
    double beta = 1.0/4.0;
    double gamma = 1.0/2.0;
    double a0 = 1.0 / (beta * dt * dt);
    double a1 = gamma / (beta * dt);
    double a2 = 1.0 / (beta * dt);
    double a3 = 1.0 / (2.0 * beta) - 1.0;
    double a4 = gamma / beta - 1.0;
    double a5 = dt * (gamma / (2.0 * beta) - 1.0);

    MatD K_eff = Kff + a1 * Cff + a0 * Mff;
    Eigen::FullPivLU<MatD> K_eff_solver;
    K_eff_solver.compute(K_eff);
    // PartialPivLU does not provide an .info() method; check invertibility instead.
    if (!K_eff_solver.isInvertible()) throw runtime_error("K_eff factorization failed");

    // Storage for full histories
    MatD U = MatD::Zero(n, n_steps);
    MatD V = MatD::Zero(n, n_steps);
    MatD A = MatD::Zero(n, n_steps);

    // set initial conditions (free and constrained) using the full-size A0_full
    for (int i = 0; i < n; ++i) { U(i, 0) = U0(i); V(i, 0) = V0(i); A(i, 0) = A0_full(i); }
    VecD U_prev_f(static_cast<int>(free.size())); for (int i = 0; i < (int)free.size(); ++i) U_prev_f(i) = U0(free[i]);
    VecD V_prev_f(static_cast<int>(free.size())); for (int i = 0; i < (int)free.size(); ++i) V_prev_f(i) = V0(free[i]);
    VecD A_prev_f(static_cast<int>(free.size())); for (int i = 0; i < (int)free.size(); ++i) A_prev_f(i) = A0_full(free[i]);

    for (int k = 0; k < n_steps - 1; ++k) {
        double tnext = t(k+1);
        // get F_{k+1} full
        VecD Fk1_full = F ? F(tnext, k+1) : VecD::Zero(n);
        VecD Fk1_f(free.size()); for (int i=0;i<(int)free.size();++i) Fk1_f(i) = Fk1_full(free[i]);

        // RHS = F_{k+1}^f + Mff(a0 U_k^f + a2 V_k^f + a3 A_k^f) + Cff(a1 U_k^f + a4 V_k^f + a5 A_k^f)
        VecD RHS = Fk1_f
            + Mff * (a0 * U_prev_f + a2 * V_prev_f + a3 * A_prev_f)
            + Cff * (a1 * U_prev_f + a4 * V_prev_f + a5 * A_prev_f);

        VecD Uf_k1 = K_eff_solver.solve(RHS);

        VecD Af_k1 = a0 * (Uf_k1 - U_prev_f) - a2 * V_prev_f - a3 * A_prev_f;
        VecD Vf_k1 = V_prev_f + dt * ((1.0 - gamma) * A_prev_f + gamma * Af_k1);

        // store into full U,V,A
        for (int i=0;i<(int)free.size();++i) {
            int idx = free[i];
            U(idx, k+1) = Uf_k1(i);
            V(idx, k+1) = Vf_k1(i);
            A(idx, k+1) = Af_k1(i);
        }
        // constrained DOFs remain 0 by default (or keep their values if desired)

        // prepare for next step
        U_prev_f = Uf_k1;
        V_prev_f = Vf_k1;
        A_prev_f = Af_k1;
    }

    return {t, U, V, A};
}

tuple<VecD, VecD, VecD> calculer_energies_dans_le_temps(const MatD &M, const MatD &K, const MatD &U, const MatD &V) {
    int n_steps = static_cast<int>(U.cols());
    VecD Ek = VecD::Zero(n_steps);
    VecD Ep = VecD::Zero(n_steps);
    for (int k=0;k<n_steps;++k) {
        VecD v = V.col(k);
        VecD u = U.col(k);
        Ek(k) = 0.5 * v.transpose() * (M * v);
        Ep(k) = 0.5 * u.transpose() * (K * u);
    }
    VecD Et = Ek + Ep;
    return {Ek, Ep, Et};
}

} // namespace

namespace digital_twin::back_end::fem {

// Variant of integrer_newmark_beta that consumes a precomputed force matrix Fmat
// with shape (n, n_steps). Each column k corresponds to F at time step k.
std::tuple<VecD, MatD, MatD, MatD> integrer_newmark_beta_with_forces(
    const MatD &M,
    const MatD &C,
    const MatD &K,
    const MatD &Fmat,
    double dt
) {
    if (dt <= 0.0) throw invalid_argument("dt must be > 0");
    if (M.rows() != M.cols() || M.rows() != C.rows() || M.rows() != K.rows()) throw invalid_argument("M,C,K must be same square size");
    int n = static_cast<int>(M.rows());
    if (Fmat.rows() != n) throw invalid_argument("Fmat rows must equal DOFs n");
    int n_steps = static_cast<int>(Fmat.cols());
    if (n_steps < 2) throw invalid_argument("Fmat must have at least 2 columns (timesteps)");

    double t_max = dt * (n_steps - 1);
    VecD t = VecD::LinSpaced(n_steps, 0.0, dt * (n_steps - 1));

    // reuse the same code as integrer_newmark_beta but reading forces from Fmat
    auto constrained = digital_twin::back_end::fem::detect_constrained_ddls(M, K);
    vector<char> is_constrained(n, 0);
    for (int idx : constrained) if (idx>=0 && idx<n) is_constrained[idx]=1;
    vector<int> free;
    for (int i=0;i<n;++i) if (!is_constrained[i]) free.push_back(i);
    if (free.empty()) throw runtime_error("No free DOFs for integration");

    MatD Mff(free.size(), free.size());
    MatD Kff(free.size(), free.size());
    MatD Cff(free.size(), free.size());
    for (int i=0;i<(int)free.size();++i) for (int j=0;j<(int)free.size();++j) {
        Mff(i,j) = M(free[i], free[j]);
        Kff(i,j) = K(free[i], free[j]);
        Cff(i,j) = C(free[i], free[j]);
    }

    VecD U0 = VecD::Zero(n);
    VecD V0 = VecD::Zero(n);
    VecD A0_full = VecD::Zero(n);

    // compute initial A0 using first column of Fmat
    VecD F0_full = Fmat.col(0);
    VecD F0f(static_cast<int>(free.size()));
    for (int i = 0; i < (int)free.size(); ++i) F0f(i) = F0_full(free[i]);
    VecD U0f(static_cast<int>(free.size())); VecD V0f(static_cast<int>(free.size()));
    for (int i = 0; i < (int)free.size(); ++i) { U0f(i) = U0(free[i]); V0f(i) = V0(free[i]); }
    VecD A0f = Mff.ldlt().solve(F0f - Cff * V0f - Kff * U0f);
    for (int i = 0; i < (int)free.size(); ++i) A0_full(free[i]) = A0f(i);

    double beta = 1.0/4.0;
    double gamma = 1.0/2.0;
    double a0 = 1.0 / (beta * dt * dt);
    double a1 = gamma / (beta * dt);
    double a2 = 1.0 / (beta * dt);
    double a3 = 1.0 / (2.0 * beta) - 1.0;
    double a4 = gamma / beta - 1.0;
    double a5 = dt * (gamma / (2.0 * beta) - 1.0);

    MatD K_eff = Kff + a1 * Cff + a0 * Mff;
    Eigen::FullPivLU<MatD> K_eff_solver;
    K_eff_solver.compute(K_eff);
    if (!K_eff_solver.isInvertible()) throw runtime_error("K_eff factorization failed");

    MatD U = MatD::Zero(n, n_steps);
    MatD V = MatD::Zero(n, n_steps);
    MatD A = MatD::Zero(n, n_steps);

    for (int i = 0; i < n; ++i) { U(i, 0) = U0(i); V(i, 0) = V0(i); A(i, 0) = A0_full(i); }
    VecD U_prev_f(static_cast<int>(free.size())); for (int i = 0; i < (int)free.size(); ++i) U_prev_f(i) = U0(free[i]);
    VecD V_prev_f(static_cast<int>(free.size())); for (int i = 0; i < (int)free.size(); ++i) V_prev_f(i) = V0(free[i]);
    VecD A_prev_f(static_cast<int>(free.size())); for (int i = 0; i < (int)free.size(); ++i) A_prev_f(i) = A0_full(free[i]);

    for (int k = 0; k < n_steps - 1; ++k) {
        // read F_{k+1} from Fmat
        VecD Fk1_full = Fmat.col(k+1);
        VecD Fk1_f(free.size()); for (int i=0;i<(int)free.size();++i) Fk1_f(i) = Fk1_full(free[i]);

        VecD RHS = Fk1_f
            + Mff * (a0 * U_prev_f + a2 * V_prev_f + a3 * A_prev_f)
            + Cff * (a1 * U_prev_f + a4 * V_prev_f + a5 * A_prev_f);

        VecD Uf_k1 = K_eff_solver.solve(RHS);

        VecD Af_k1 = a0 * (Uf_k1 - U_prev_f) - a2 * V_prev_f - a3 * A_prev_f;
        VecD Vf_k1 = V_prev_f + dt * ((1.0 - gamma) * A_prev_f + gamma * Af_k1);

        for (int i=0;i<(int)free.size();++i) {
            int idx = free[i];
            U(idx, k+1) = Uf_k1(i);
            V(idx, k+1) = Vf_k1(i);
            A(idx, k+1) = Af_k1(i);
        }

        U_prev_f = Uf_k1;
        V_prev_f = Vf_k1;
        A_prev_f = Af_k1;
    }

    return {t, U, V, A};
}

} // namespace
