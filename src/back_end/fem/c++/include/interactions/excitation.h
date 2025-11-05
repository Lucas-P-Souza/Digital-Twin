#pragma once

// excitation.h
// C++ translation of interactions/excitation.py
// Provides factories for localized time-envelope force providers (trapezoidal pulses),
// composition utilities (summation) and time-shifting helpers.
//
// Design notes:
// - Uses Eigen::VectorXd for force vectors (dynamically sized). Eigen provides expression
//   templates and contiguous storage similar to NumPy arrays; here we use it for math and
//   for compatibility with the FEM core which also uses Eigen.
// - ForceProvider is an std::function<VecD(double t, int k)> where `t` is the time in
//   seconds and `k` is a step index (kept for API parity with Python code). The provider
//   returns an Eigen::VectorXd of length N (number of DOFs/nodes).
// - Headers intentionally avoid `using namespace std;` and keep `std::` explicit per project rules.

#include <Eigen/Dense>
#include <functional>
#include <vector>

namespace digital_twin::back_end::interactions {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;

// Signature for time-dependent force providers.
// - t: time in seconds
// - k: integer time-step index (kept for compatibility; integrators may use it)
using ForceProvider = std::function<VecD(double /*t*/, int /*k*/) >;

// Create a localized trapezoidal force provider.
// Parameters:
// - N: total length of returned vectors (number of DOFs/equation rows)
// - node_index: index (0-based) of the node where the force is applied
// - F_max: peak magnitude of the force (units: Newton)
// - t_rise: duration of ramp-up (s)
// - t_hold: duration of steady hold (s)
// - t_decay: duration of ramp-down (s)
// - t0: absolute time offset when the pulse begins (defaults to 0.0)
// Returns: a ForceProvider lambda that constructs an Eigen::VectorXd each call.
ForceProvider make_localized_trapezoid(int N, int node_index, double F_max,
                                      double t_rise, double t_hold, double t_decay,
                                      double t0 = 0.0);

// Sum multiple providers into a single provider. Each provider must return a vector
// of length N. If a provider returns a vector of a different length, it will be ignored
// (defensive behaviour that mirrors the Python implementation).
// Parameters:
// - N: expected vector length
// - providers: vector of ForceProvider callables
// Returns: ForceProvider which on call returns the element-wise sum.
ForceProvider sum_providers(int N, const std::vector<ForceProvider> &providers);

// Time-shift a provider by t_offset seconds: returns provider_shift(t,k) = base(t + t_offset, k)
// This is a cheap wrapper that captures the base provider by value (copy of std::function).
ForceProvider time_shift(const ForceProvider &base, double t_offset);

} // namespace digital_twin::back_end::interactions
