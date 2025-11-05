// excitation.cpp
// Implementation of localized force providers and composition utilities.

#include "interactions/excitation.h"
#include <stdexcept>
#include <cmath>
// Allow a few commonly-used std symbols unqualified in this translation unit.
using std::invalid_argument;
using std::out_of_range;
using std::vector;
using std::floor;

namespace digital_twin::back_end::interactions {

ForceProvider make_localized_trapezoid(int N, int node_index, double F_max,
                                      double t_rise, double t_hold, double t_decay,
                                      double t0) {
    if (N <= 0) throw std::invalid_argument("N must be > 0");
    if (node_index < 0 || node_index >= N) throw std::out_of_range("node_index out of range");
    // Capture parameters by value. The returned lambda constructs an Eigen::VectorXd of length N
    // on each call. For real-time/high-performance usage you can wrap this provider with a
    // pre-allocated buffer to avoid repeated allocations.
    return [=](double t, int /*k*/) -> VecD {
        VecD out = VecD::Zero(N);
        double local_t = t - t0; // relative time since pulse start
        // amplitude envelope: linear ramps (alternatively could use smoother curves)
        auto amp = [&](double tt) -> double {
            if (tt < 0.0) return 0.0;
            if (t_rise > 0.0 && tt < t_rise) return F_max * (tt / t_rise);
            if (tt < (t_rise + t_hold)) return F_max;
            if (t_decay > 0.0 && tt < (t_rise + t_hold + t_decay)) return F_max * (1.0 - (tt - (t_rise + t_hold)) / t_decay);
            return 0.0;
        };
        double a = amp(local_t);
        if (a != 0.0) out.coeffRef(node_index) = a;
        return out;
    };
}

ForceProvider sum_providers(int N, const std::vector<ForceProvider> &providers) {
    // Copy providers vector by value into lambda to keep it alive.
    return [=](double t, int k) -> VecD {
        VecD out = VecD::Zero(N);
        for (const auto &p : providers) {
            if (!p) continue;
            VecD v = p(t, k);
            if (static_cast<int>(v.size()) == N) out += v;
            // if size doesn't match, ignore (defensive, mirrors Python behaviour)
        }
        return out;
    };
}

ForceProvider time_shift(const ForceProvider &base, double t_offset) {
    // Return a wrapper that calls base(t + t_offset, k)
    ForceProvider bcopy = base; // copy std::function
    return [bcopy, t_offset](double t, int k) -> VecD {
        return bcopy(t + t_offset, k);
    };
}

} // namespace
