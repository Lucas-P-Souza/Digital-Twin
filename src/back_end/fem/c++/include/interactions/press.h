#pragma once

// press.h
// C++ translation of interactions/press.py
// Implements PressEvent, Segment and utilities to build time segments and run a
// segmented Newmark integration where local stiffness/damping are added during
// press windows.
//
// The implementation aims to be a faithful C++ counterpart of the Python code
// while using Eigen for matrices/vectors and std containers for ownership.

#include <Eigen/Dense>
#include <functional>
#include <vector>
#include <memory>
#include <optional>
#include <tuple>
#include <unordered_map>

#include "../fem/time_integration.h" // for integrator types

namespace digital_twin::back_end::interactions {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using fem::ForceProvider; // typedef from fem/time_integration.h

// PressEvent holds a single press (finger) event on a node.
// Fields:
// - node: 0-based node index where the press acts (must be internal node — no Dirichlet ends)
// - t_on, t_off: activation window [t_on, t_off)
// - ks: maximum additional stiffness (N/m)
// - cs: optional local damping (N·s/m)
// - t_montee: optional rise time for the symmetric polynomial profile
// - t_plateau: optional plateau duration for the profile
// - n_sous_segments: subdivisions used when building a profiled segment decomposition
struct PressEvent {
    int node = -1;
    double t_on = 0.0;
    double t_off = 0.0;
    double ks = 0.0;
    double cs = 0.0;
    std::optional<double> t_montee;   // optional rise time
    std::optional<double> t_plateau;  // optional plateau time
    int n_sous_segments = 20;         // subdivision for rise/fall

    // Validate and normalize (throw if invalid). Returns *this for chaining.
    PressEvent &normalize();
};

// Segment represents a time interval [t_start, t_end) and a map of active presses.
// active map: node_index -> tuple(ks_max, cs, ref_to_event)
struct Segment {
    double t_start = 0.0;
    double t_end = 0.0;
    std::unordered_map<int, std::tuple<double, double, std::shared_ptr<PressEvent>>> active;

    double duration() const { return t_end - t_start; }
};

// Create a local stiffness matrix Kp with ks added on the diagonal at index 'node'.
// The returned matrix has shape (n_nodes x n_nodes) and contains only the local contribution.
MatD make_local_spring(int n_nodes, int node, double ks);

// Same for a local damper matrix Cp (added on diagonal).
MatD make_local_damper(int n_nodes, int node, double cs);

// Build coarse segments from press events. This mirrors build_press_segments in Python.
std::vector<Segment> build_press_segments(
    int n_nodes,
    const std::vector<PressEvent> &press_events,
    double t_start = 0.0,
    std::optional<double> t_end = std::nullopt
);

// Build a profiled segmentation that subdivides rise/fall windows (like _build_segments_profiled).
std::vector<Segment> build_profiled_segments(
    int n_nodes,
    const std::vector<PressEvent> &press_events,
    double T_total
);

// Polynomial symmetric profile utility (cubical-like ease-in/ease-out with plateau).
// Returns the effective ks(t) between 0 and k_max.
double profil_polynomial_symmetric(double t, double t_debut, double t_montee, double t_plateau, double k_max);

// Simulate system with segmented press events.
// Parameters:
// - M: mass matrix (n x n)
// - K_base: base stiffness matrix (n x n)
// - alpha, beta: Rayleigh damping coefficients such that C_base = alpha*M + beta*K_base
// - F_base: a ForceProvider that returns the excitation for the whole system (can be nullptr)
// - dt: time step (s)
// - press_events: vector of PressEvent objects
// - T_total: total simulation time (s)
// - U0, V0: optional initial displacement/velocity vectors
// Returns: tuple(t_vector, U_hist, V_hist, A_hist) — shapes similar to Python version
std::tuple<VecD, MatD, MatD, MatD> simulate_with_press(
    const MatD &M,
    const MatD &K_base,
    double alpha,
    double beta,
    const ForceProvider &F_base,
    double dt,
    const std::vector<PressEvent> &press_events,
    double T_total,
    const VecD *U0 = nullptr,
    const VecD *V0 = nullptr
);

} // namespace
