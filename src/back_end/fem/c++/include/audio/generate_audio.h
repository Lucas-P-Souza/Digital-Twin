#pragma once

// generate_audio.h
// C++ translation of back_end/audio/generate_audio_from_positions.py
// Focus: core audio computation logic — resampling, normalization, and WAV PCM16 writing.
// Uses Eigen for numerical containers and STL for file/IO and containers.
//
// This header exposes two high-level convenience functions mirroring the Python API:
// - std::string generate_audio_from_csv(const std::string &csv_path, const std::string &output_path="")
// - void generate_multiple_positions_audio(const std::string &csv_path)
//
// Additionally it exposes the lower-level functions that are more useful for tests and
// for pybind11 wrapping:
// - Eigen::VectorXd resample_linear(const Eigen::VectorXd &time_src, const Eigen::VectorXd &y_src, int n_samples)
// - std::vector<int16_t> float_to_int16(const Eigen::VectorXd &data_norm)
// - void write_wav_pcm16(const std::string &path, int sample_rate, const std::vector<int16_t> &samples)
//
// Notes:
// - The CSV parsing implementation here is intentionally small and permissive: it assumes
//   a well-formed CSV with a header row, a numeric 't' column, and columns named 'u_<i>'.
// - The resampling uses a linear (piecewise) interpolation equivalent to scipy.interpolate.interp1d(kind='linear').
// - The WAV writer writes a simple 16-bit PCM WAV file with a correct RIFF header.
// - For real-time use do not use the CSV reader or WAV writer inside an audio callback; instead
//   generate samples offline and stream them to the audio device. The core functions are
//   designed to be wrapped by pybind11 or called directly from C++ tests.

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace digital_twin::back_end::audio {

using VecD = Eigen::VectorXd;
using MatD = Eigen::MatrixXd;

// Read a simple CSV file into a matrix of doubles. Returns header column names via out_headers.
// This is a minimal CSV reader: it supports comma-separated numeric fields and a header row.
// For robustness in production prefer a dedicated CSV parsing library.
MatD csv_read_numeric(const std::string &csv_path, std::vector<std::string> &out_headers);

// Resample y_src defined at time_src into n_samples uniformly spaced between time_src[0] and time_src[end].
// This mirrors numpy.linspace + interp1d(kind='linear').
// - time_src: strictly increasing time vector (length >= 2)
// - y_src: source samples aligned to time_src (same length)
// - n_samples: number of output samples to produce
// Returns: Eigen::VectorXd of size n_samples
VecD resample_linear(const VecD &time_src, const VecD &y_src, int n_samples);

// Normalize a vector in-place dividing by max(abs(x)). If max==0, leaves vector unchanged.
void normalize_inplace(VecD &v);

// Convert normalized floating samples in [-1,1] to PCM16 (int16_t) using full-scale 32767.
std::vector<int16_t> float_to_int16(const VecD &data_norm);

// Write a little-endian PCM16 WAV file. Overwrites existing file.
// - samples: interleaved PCM16 samples (mono)
// - sample_rate: e.g., 44100
void write_wav_pcm16(const std::string &path, int sample_rate, const std::vector<int16_t> &samples);

// High-level convenience: mirror generate_audio_from_csv in Python.
// - csv_path: path to CSV containing 't' and 'u_<i>' columns
// - output_path: optional explicit WAV output path. If empty, writes to ../results/plots/string_middle.wav relative to module.
// Returns the path written.
std::string generate_audio_from_csv(const std::string &csv_path = "", const std::string &output_path = "");

// High-level convenience: mirror generate_multiple_positions_audio in Python.
// Writes one WAV per selected listening position.
void generate_multiple_positions_audio(const std::string &csv_path = "");

// Variant APIs for automated comparisons
// Variant A: control lowpass cutoff (set cutoff_hz <= 0 to skip lowpass)
std::string generate_audio_variant_A(const std::string &csv_path = "", const std::string &output_path = "", double cutoff_hz = 12000.0, bool apply_lowpass = true);

// Variant B: RMS normalization. If target_rms <= 0 the function will try to infer a reference WAV
// RMS from common locations; otherwise it will scale the generated signal to have RMS == target_rms.
std::string generate_audio_variant_B(const std::string &csv_path = "", const std::string &output_path = "", double target_rms = -1.0);

// Utility: compute RMS of an existing PCM16 WAV file (returns -1.0 on failure)
double read_wav_pcm16_rms(const std::string &wav_path);

} // namespace
