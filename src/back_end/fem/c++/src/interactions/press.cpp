// press.cpp
// Implementation of PressEvent utilities and simulate_with_press.

#include "interactions/press.h"
#include <algorithm>
#include <stdexcept>
#include <set>
// Common std symbols used unqualified in this TU
using std::invalid_argument;
using std::out_of_range;
using std::vector;
using std::set;
using std::max;
using std::make_shared;
using std::shared_ptr;
using std::move;

namespace digital_twin::back_end::interactions {

using fem::integrer_newmark_beta; // integrator used to compute each segment

// --------- PressEvent methods ---------
PressEvent &PressEvent::normalize() {
    if (t_off <= t_on) throw std::invalid_argument("PressEvent.t_off must be > t_on");
    if (ks <= 0.0) throw std::invalid_argument("PressEvent.ks must be > 0");
    if (cs < 0.0) throw std::invalid_argument("PressEvent.cs must be >= 0");
    if (n_sous_segments < 1) n_sous_segments = 1;
    return *this;
}

// --------- local matrices helpers ---------
MatD make_local_spring(int n_nodes, int node, double ks) {
    if (node <= 0 || node >= n_nodes - 1) throw std::out_of_range("make_local_spring: node must be internal");
    if (ks <= 0.0) throw std::invalid_argument("ks must be > 0");
    MatD K = MatD::Zero(n_nodes, n_nodes);
    K(node, node) += ks;
    return K;
}

MatD make_local_damper(int n_nodes, int node, double cs) {
    if (node <= 0 || node >= n_nodes - 1) throw std::out_of_range("make_local_damper: node must be internal");
    if (cs <= 0.0) throw std::invalid_argument("cs must be > 0");
    MatD C = MatD::Zero(n_nodes, n_nodes);
    C(node, node) += cs;
    return C;
}

// --------- segment builders ---------
static std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> out;
    if (n <= 0) return out;
    if (n == 1) { out.push_back(a); return out; }
    out.reserve(n);
    double step = (b - a) / static_cast<double>(n - 1);
    for (int i = 0; i < n; ++i) out.push_back(a + i * step);
    return out;
}

std::vector<Segment> build_press_segments(
    int n_nodes,
    const std::vector<PressEvent> &press_events,
    double t_start,
    std::optional<double> t_end
) {
    // Normalize events and validate nodes
    std::vector<std::shared_ptr<PressEvent>> events;
    events.reserve(press_events.size());
    for (const auto &ev : press_events) {
        auto p = std::make_shared<PressEvent>(ev);
        p->normalize();
        if (p->node <= 0 || p->node >= n_nodes - 1) throw std::out_of_range("build_press_segments: event.node must be internal");
        events.push_back(p);
    }

    std::set<double> cuts;
    if (t_end.has_value()) {
        if (t_end.value() <= t_start) throw std::invalid_argument("t_end must be > t_start");
        cuts.insert(t_start);
        cuts.insert(t_end.value());
    }
    for (const auto &p : events) {
        cuts.insert(p->t_on);
        cuts.insert(p->t_off);
    }
    std::vector<double> cut_times(cuts.begin(), cuts.end());
    if (cut_times.empty()) return {};

    std::vector<Segment> segments;
    for (size_t i = 0; i + 1 < cut_times.size(); ++i) {
        double a = cut_times[i];
        double b = cut_times[i + 1];
        if (b <= a) continue;
        Segment s;
        s.t_start = a;
        s.t_end = b;
        for (const auto &p : events) {
            if (p->t_on <= a && a < p->t_off) {
                s.active.emplace(p->node, std::make_tuple(p->ks, p->cs, p));
            }
        }
        segments.push_back(std::move(s));
    }
    return segments;
}

std::vector<Segment> build_profiled_segments(
    int n_nodes,
    const std::vector<PressEvent> &press_events,
    double T_total
) {
    // Normalize events and validate nodes
    std::vector<std::shared_ptr<PressEvent>> events;
    events.reserve(press_events.size());
    for (const auto &ev : press_events) {
        auto p = std::make_shared<PressEvent>(ev);
        p->normalize();
        if (p->node <= 0 || p->node >= n_nodes - 1) throw std::out_of_range("build_profiled_segments: event.node must be internal");
        events.push_back(p);
    }

    std::vector<double> cut_times;
    cut_times.push_back(0.0);
    cut_times.push_back(T_total);

    for (const auto &p : events) {
        double dur = std::max(0.0, p->t_off - p->t_on);
        double t_montee = p->t_montee.has_value() ? p->t_montee.value() : 0.25 * dur;
        double t_plateau = p->t_plateau.has_value() ? p->t_plateau.value() : std::max(0.0, dur - 2.0 * t_montee);
        double t_rise_end = p->t_on + t_montee;
        double t_fall_start = p->t_off - t_montee;
        int nseg = std::max(1, p->n_sous_segments);
        // add event boundaries and subdivisions
        cut_times.push_back(p->t_on);
        cut_times.push_back(p->t_off);
        auto rise = linspace(p->t_on, t_rise_end, nseg + 1);
        auto fall = linspace(t_fall_start, p->t_off, nseg + 1);
        cut_times.insert(cut_times.end(), rise.begin(), rise.end());
        cut_times.insert(cut_times.end(), fall.begin(), fall.end());
    }

    // uniquify and sort
    std::set<double> uniq;
    for (double x : cut_times) if (x >= 0.0 && x <= T_total) uniq.insert(x);
    std::vector<double> sorted(uniq.begin(), uniq.end());

    std::vector<Segment> segments;
    for (size_t i = 0; i + 1 < sorted.size(); ++i) {
        double a = sorted[i];
        double b = sorted[i + 1];
        if (b <= a) continue;
        Segment s;
        s.t_start = a;
        s.t_end = b;
        for (const auto &p : events) {
            if (p->t_on <= a && a < p->t_off) {
                s.active.emplace(p->node, std::make_tuple(p->ks, p->cs, p));
            }
        }
        segments.push_back(std::move(s));
    }
    return segments;
}

// Cubic symmetric profile with plateau; mirrors the Python function _profil_polynomial_symetrique.
double profil_polynomial_symmetric(double t, double t_debut, double t_montee, double t_plateau, double k_max) {
    double t_fin_montee = t_debut + t_montee;
    double t_fin_plateau = t_fin_montee + t_plateau;
    double t_fin_descente = t_fin_plateau + t_montee;
    if (t < t_debut) return 0.0;
    else if (t < t_fin_montee) {
        double s = (t - t_debut) / std::max(1e-12, t_montee);
        return k_max * (3.0 * s * s - 2.0 * s * s * s);
    } else if (t < t_fin_plateau) return k_max;
    else if (t < t_fin_descente) {
        double s = (t_fin_descente - t) / std::max(1e-12, t_montee);
        return k_max * (3.0 * s * s - 2.0 * s * s * s);
    } else return 0.0;
}

// Helper: time-shift a provider and add integer k offset (kept for API parity)
static ForceProvider decaler_force(const ForceProvider &F, double t_offset, int k_offset) {
    if (!F) return ForceProvider();
    return [F, t_offset, k_offset](double t_local, int k_local) -> VecD {
        return F(t_local + t_offset, k_local + k_offset);
    };
}

// Main simulation routine: segmented integration with local K/C modifications during press windows.
std::tuple<VecD, MatD, MatD, MatD> simulate_with_press(
    const MatD &M,
    const MatD &K_base,
    double alpha,
    double beta,
    const ForceProvider &F_base,
    double dt,
    const std::vector<PressEvent> &press_events,
    double T_total,
    const VecD *U0,
    const VecD *V0
) {
    int n = static_cast<int>(M.rows());
    if (K_base.rows() != n || K_base.cols() != n) throw std::invalid_argument("K_base must have same shape as M");
    if (dt <= 0.0 || T_total <= 0.0) throw std::invalid_argument("dt and T_total must be > 0");

    std::vector<PressEvent> events = press_events; // copy
    std::vector<Segment> segs = build_profiled_segments(n, events, T_total);
    MatD C_base = alpha * M + beta * K_base;

    // If no segmentation required, fallback to single integrator call
    if (segs.empty()) {
        return integrer_newmark_beta(M, C_base, K_base, F_base, dt, T_total, U0, V0, nullptr);
    }

    VecD U_prev = (U0 ? *U0 : VecD::Zero(n));
    VecD V_prev = (V0 ? *V0 : VecD::Zero(n));

    std::vector<VecD> t_pieces;
    std::vector<MatD> U_pieces, V_pieces, A_pieces;
    double t_acc = 0.0;
    int k_acc = 0;
    bool first = true;

    for (const auto &seg : segs) {
        double T_seg = seg.duration();
        if (T_seg <= 0.0) continue;
        MatD K_seg = K_base;
        MatD C_local = MatD::Zero(n, n);
        if (!seg.active.empty()) {
            double t_mid = seg.t_start + 0.5 * T_seg;
            for (const auto &kv : seg.active) {
                int j = kv.first;
                double ks_max = std::get<0>(kv.second);
                double cs = std::get<1>(kv.second);
                auto ev_ptr = std::get<2>(kv.second);
                double dur = std::max(0.0, ev_ptr ? (ev_ptr->t_off - ev_ptr->t_on) : 0.0);
                double t_montee = ev_ptr && ev_ptr->t_montee.has_value() ? ev_ptr->t_montee.value() : 0.25 * dur;
                double t_plateau = ev_ptr && ev_ptr->t_plateau.has_value() ? ev_ptr->t_plateau.value() : std::max(0.0, dur - 2.0 * t_montee);
                double ks_eff = profil_polynomial_symmetric(t_mid, ev_ptr ? ev_ptr->t_on : 0.0, t_montee, t_plateau, ks_max);
                K_seg(j, j) += ks_eff;
                if (cs > 0.0) C_local(j, j) += cs;
            }
        }
    // Use the fixed Rayleigh damping computed from the baseline K_base
    // and add any local damping contributions in C_local. This prevents
    // the Rayleigh term β·K from changing during press-induced K_seg changes.
    MatD C_seg = C_base + C_local;
        ForceProvider F_seg = decaler_force(F_base, seg.t_start, k_acc);

        auto [t_loc, U_loc, V_loc, A_loc] = integrer_newmark_beta(M, C_seg, K_seg, F_seg, dt, T_seg, &U_prev, &V_prev, nullptr);

        if (first) {
            // convert local times to global by adding segment start
            VecD tglob = t_loc;
            for (int ii = 0; ii < tglob.size(); ++ii) tglob(ii) += seg.t_start;
            t_pieces.push_back(tglob);
            U_pieces.push_back(U_loc);
            V_pieces.push_back(V_loc);
            A_pieces.push_back(A_loc);
            first = false;
        } else {
            // skip first column to avoid duplication at segment boundary
            int cols = static_cast<int>(t_loc.size());
            if (cols > 1) {
                VecD tail = t_loc.tail(cols - 1);
                for (int ii = 0; ii < tail.size(); ++ii) tail(ii) += seg.t_start;
                t_pieces.push_back(tail);
                U_pieces.push_back(U_loc.block(0, 1, n, cols - 1));
                V_pieces.push_back(V_loc.block(0, 1, n, cols - 1));
                A_pieces.push_back(A_loc.block(0, 1, n, cols - 1));
            }
        }

        // update previous state to last column of this segment
        U_prev = U_loc.col(U_loc.cols() - 1);
        V_prev = V_loc.col(V_loc.cols() - 1);

        t_acc += t_loc(t_loc.size() - 1);
        k_acc += (U_loc.cols() - 1);
    }

    // Concatenate pieces horizontally. First compute total columns.
    int total_cols = 0;
    for (const auto &m : U_pieces) total_cols += m.cols();
    MatD U_hist = MatD::Zero(n, total_cols);
    MatD V_hist = MatD::Zero(n, total_cols);
    MatD A_hist = MatD::Zero(n, total_cols);

    // Concatenate t pieces into single vector
    std::vector<double> t_all;
    t_all.reserve( (t_pieces.size() ? (t_pieces.size() * 10) : 0) );
    int col_pos = 0;
    for (size_t i = 0; i < U_pieces.size(); ++i) {
        const MatD &Um = U_pieces[i];
        const MatD &Vm = V_pieces[i];
        const MatD &Am = A_pieces[i];
        int cols = Um.cols();
        if (cols == 0) continue;
        U_hist.block(0, col_pos, n, cols) = Um;
        V_hist.block(0, col_pos, n, cols) = Vm;
        A_hist.block(0, col_pos, n, cols) = Am;
        // append times
        const VecD &tv = t_pieces[i];
        for (int k = 0; k < tv.size(); ++k) t_all.push_back(tv(k));
        col_pos += cols;
    }

    VecD t_vec = VecD::Zero(static_cast<int>(t_all.size()));
    for (int i = 0; i < static_cast<int>(t_all.size()); ++i) t_vec(i) = t_all[i];

    return {t_vec, U_hist, V_hist, A_hist};
}

} // namespace
