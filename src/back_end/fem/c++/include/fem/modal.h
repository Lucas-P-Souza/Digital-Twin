#pragma once
// modal.h
// Modal analysis utilities translated from modal.py
// - detect constrained DOFs
// - solve generalized eigenvalue problem K v = lambda M v and return modal frequencies and modes

#include <Eigen/Dense>
#include <vector>
#include <utility>
#include <utility>

namespace digital_twin::back_end::fem {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;

// Detect constrained DOFs using the same convention as formulation::detect_constrained_ddls
std::vector<int> detecter_ddl_contraints_mk(const MatD &M, const MatD &K, double atol = 1e-12);

// Calculate the first `num_modes` frequencies (Hz) and modal shapes (n_nodes x num_modes)
// - M, K: global matrices (should be symmetric)
// - Returns pair (freqs_hz, modes_full)
std::pair<VecD, MatD> calculer_frequences_et_modes(const MatD &M, const MatD &K, int num_modes = 4);

} // namespace
