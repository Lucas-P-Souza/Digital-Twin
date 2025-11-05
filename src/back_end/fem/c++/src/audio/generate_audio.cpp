// generate_audio.cpp
// C++ translation of generate_audio_from_positions.py (core audio generation functions)
// Uses Eigen for numeric containers and simple, dependency-free WAV writing.


#include "audio/generate_audio.h"

#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <filesystem>

namespace fs = std::filesystem;

// Common std symbols used unqualified in this translation unit
using std::vector;
using std::string;
using std::size_t;
using std::max;

namespace digital_twin::back_end::audio {

// -----------------------------
// CSV reader (minimal)
// -----------------------------
MatD csv_read_numeric(const std::string &csv_path, std::vector<std::string> &out_headers) {
    std::ifstream ifs(csv_path);
    if (!ifs) throw std::runtime_error("csv_read_numeric: cannot open file: " + csv_path);

    // read header
    std::string line;
    if (!std::getline(ifs, line)) throw std::runtime_error("csv_read_numeric: empty file");
    std::stringstream ss(line);
    out_headers.clear();
    std::string col;
    while (std::getline(ss, col, ',')) {
        // trim whitespace
        size_t a = col.find_first_not_of(" \t\r\n");
        size_t b = col.find_last_not_of(" \t\r\n");
        if (a == std::string::npos) out_headers.push_back("");
        else out_headers.push_back(col.substr(a, b - a + 1));
    }

    std::vector<std::vector<double>> columns(out_headers.size());

    // read numeric lines
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::stringstream ssline(line);
        std::string token;
        size_t colidx = 0;
        while (std::getline(ssline, token, ',')) {
            if (colidx >= columns.size()) break; // ignore extra tokens
            // parse double
            try {
                double v = std::stod(token);
                columns[colidx].push_back(v);
            } catch (const std::exception &) {
                // non-numeric -> store NaN
                columns[colidx].push_back(std::numeric_limits<double>::quiet_NaN());
            }
            ++colidx;
        }
        // if fewer tokens than headers, fill rest with NaN
        while (colidx < columns.size()) { columns[colidx].push_back(std::numeric_limits<double>::quiet_NaN()); ++colidx; }
    }

    // verify consistent column lengths
    size_t nrows = 0;
    for (auto &c : columns) if (c.size() > nrows) nrows = c.size();
    MatD out = MatD::Zero(static_cast<int>(nrows), static_cast<int>(columns.size()));
    for (size_t j = 0; j < columns.size(); ++j) {
        for (size_t i = 0; i < columns[j].size(); ++i) out(static_cast<int>(i), static_cast<int>(j)) = columns[j][i];
        for (size_t i = columns[j].size(); i < nrows; ++i) out(static_cast<int>(i), static_cast<int>(j)) = std::numeric_limits<double>::quiet_NaN();
    }
    return out;
}

// -----------------------------
// Resampling (linear interpolation)
// -----------------------------
VecD resample_linear(const VecD &time_src, const VecD &y_src, int n_samples) {
    if (time_src.size() != y_src.size()) throw std::invalid_argument("resample_linear: time and y must have same length");
    int N = static_cast<int>(time_src.size());
    if (N < 2) throw std::invalid_argument("resample_linear: need at least two source samples");
    if (n_samples < 1) throw std::invalid_argument("resample_linear: n_samples must be >= 1");

    double t0 = time_src(0);
    double t1 = time_src(N - 1);
    if (!(t1 > t0)) throw std::invalid_argument("resample_linear: time must be strictly increasing with non-zero duration");

    VecD out(n_samples);
    // produce uniform times
    for (int k = 0; k < n_samples; ++k) {
        double tt = t0 + (t1 - t0) * (static_cast<double>(k) / static_cast<double>(std::max(1, n_samples - 1)));
        // advance pointer to find interval [i, i+1] with time_src[i] <= tt <= time_src[i+1]
        // simple linear walk provides O(N + n_samples) complexity instead of O(n_samples * log N)
        static int last_i = 0; // not thread-safe but faster for sequential calls; we reset below
        (void)last_i;
    }
    // We'll implement two-pointer walk properly below
    int i = 0;
    for (int k = 0; k < n_samples; ++k) {
        double tt = t0 + (t1 - t0) * (static_cast<double>(k) / static_cast<double>(std::max(1, n_samples - 1)));
        // clamp
        if (tt <= time_src(0)) { out(k) = y_src(0); continue; }
        if (tt >= time_src(N - 1)) { out(k) = y_src(N - 1); continue; }
        // move i while tt > time_src[i+1]
        while (i + 1 < N && tt > time_src(i + 1)) ++i;
        // safety
        if (i + 1 >= N) { out(k) = y_src(N - 1); continue; }
        double t_lo = time_src(i);
        double t_hi = time_src(i + 1);
        double y_lo = y_src(i);
        double y_hi = y_src(i + 1);
        double s = (tt - t_lo) / (t_hi - t_lo);
        out(k) = y_lo + s * (y_hi - y_lo);
    }
    return out;
}

// -----------------------------
// Normalization and conversion
// -----------------------------
void normalize_inplace(VecD &v) {
    double maxabs = 0.0;
    for (int i = 0; i < v.size(); ++i) maxabs = std::max(maxabs, std::abs(v(i)));
    if (maxabs <= 0.0) return;
    v /= maxabs;
}

// Remove mean (DC) component in-place (ignores NaNs by treating them as zero)
static void remove_mean_inplace(VecD &v) {
    if (v.size() == 0) return;
    double sum = 0.0; int cnt = 0;
    for (int i = 0; i < v.size(); ++i) {
        double x = v(i);
        if (!std::isnan(x)) { sum += x; ++cnt; }
    }
    if (cnt == 0) return;
    double mean = sum / static_cast<double>(cnt);
    for (int i = 0; i < v.size(); ++i) if (!std::isnan(v(i))) v(i) -= mean; else v(i) = 0.0;
}

// Simple one-pole low-pass filter in-place. Uses RC form: alpha = dt/(RC+dt).
static void lowpass_onepole_inplace(VecD &v, int sample_rate, double cutoff_hz) {
    if (v.size() == 0) return;
    if (!(cutoff_hz > 0.0)) return;
    double dt = 1.0 / static_cast<double>(sample_rate);
    const double PI = 3.14159265358979323846;
    double RC = 1.0 / (2.0 * PI * cutoff_hz);
    double alpha = dt / (RC + dt);
    double y = v(0);
    if (std::isnan(y)) y = 0.0;
    v(0) = y;
    for (int i = 1; i < v.size(); ++i) {
        double x = v(i);
        if (std::isnan(x)) x = 0.0;
        y = y + alpha * (x - y);
        v(i) = y;
    }
}

// Apply short linear fade-in and fade-out (milliseconds) to avoid clicks
static void apply_fade_in_out(VecD &v, int sample_rate, double fade_ms) {
    if (v.size() == 0) return;
    int fade_samples = static_cast<int>(std::round((fade_ms / 1000.0) * sample_rate));
    int half = static_cast<int>(v.size() / 2);
    fade_samples = std::max(0, std::min(fade_samples, half));
    for (int i = 0; i < fade_samples; ++i) {
        double fac = static_cast<double>(i) / static_cast<double>(std::max(1, fade_samples - 1));
        v(i) *= fac;
    }
    int N = v.size();
    for (int i = 0; i < fade_samples; ++i) {
        double fac = static_cast<double>(fade_samples - i) / static_cast<double>(std::max(1, fade_samples - 1));
        v[N - 1 - i] *= fac;
    }
}

std::vector<int16_t> float_to_int16(const VecD &data_norm) {
    std::vector<int16_t> out;
    out.reserve(static_cast<size_t>(data_norm.size()));
    for (int i = 0; i < data_norm.size(); ++i) {
        double s = data_norm(i);
        if (s > 1.0) s = 1.0; if (s < -1.0) s = -1.0;
        int32_t v = static_cast<int32_t>(std::lrint(s * 32767.0));
        out.push_back(static_cast<int16_t>(v));
    }
    return out;
}

// -----------------------------
// WAV writing (PCM16 little-endian)
// -----------------------------
static void write_u32_le(std::ofstream &ofs, uint32_t v) {
    ofs.put(static_cast<char>(v & 0xFF));
    ofs.put(static_cast<char>((v >> 8) & 0xFF));
    ofs.put(static_cast<char>((v >> 16) & 0xFF));
    ofs.put(static_cast<char>((v >> 24) & 0xFF));
}
static void write_u16_le(std::ofstream &ofs, uint16_t v) {
    ofs.put(static_cast<char>(v & 0xFF));
    ofs.put(static_cast<char>((v >> 8) & 0xFF));
}

void write_wav_pcm16(const std::string &path, int sample_rate, const std::vector<int16_t> &samples) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("write_wav_pcm16: cannot open file: " + path);

    uint16_t audio_format = 1; // PCM
    uint16_t num_channels = 1; // mono
    uint32_t sample_rate_u = static_cast<uint32_t>(sample_rate);
    uint16_t bits_per_sample = 16;
    uint16_t block_align = num_channels * (bits_per_sample / 8);
    uint32_t byte_rate = sample_rate_u * block_align;
    uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(int16_t));

    // RIFF header
    ofs.write("RIFF", 4);
    write_u32_le(ofs, 36 + data_bytes); // chunk size
    ofs.write("WAVE", 4);

    // fmt subchunk
    ofs.write("fmt ", 4);
    write_u32_le(ofs, 16); // subchunk1 size
    write_u16_le(ofs, audio_format);
    write_u16_le(ofs, num_channels);
    write_u32_le(ofs, sample_rate_u);
    write_u32_le(ofs, byte_rate);
    write_u16_le(ofs, block_align);
    write_u16_le(ofs, bits_per_sample);

    // data subchunk
    ofs.write("data", 4);
    write_u32_le(ofs, data_bytes);
    // write samples (little-endian)
    for (size_t i = 0; i < samples.size(); ++i) {
        int16_t s = samples[i];
        write_u16_le(ofs, static_cast<uint16_t>(s));
    }
    ofs.close();
}

// -----------------------------
// High-level convenience functions
// -----------------------------
std::string generate_audio_from_csv(const std::string &csv_path_in, const std::string &output_path_in) {
    std::string csv_path = csv_path_in;
    if (csv_path.empty()) {
        // default path similar to Python: ../results/plots/string_positions.csv relative to this source
        fs::path p = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots" / "string_positions.csv";
        csv_path = p.string();
    }
    if (!fs::exists(csv_path)) throw std::runtime_error("CSV file not found: " + csv_path);

    std::vector<std::string> headers;
    MatD mat = csv_read_numeric(csv_path, headers);
    // find 't' and u_* columns
    int t_col = -1;
    std::vector<int> pos_cols;
    for (size_t j = 0; j < headers.size(); ++j) {
        if (headers[j] == "t") t_col = static_cast<int>(j);
        if (!headers[j].empty() && headers[j].rfind("u_", 0) == 0) pos_cols.push_back(static_cast<int>(j));
    }
    if (t_col == -1) throw std::runtime_error("generate_audio_from_csv: 't' column not found");
    if (pos_cols.empty()) throw std::runtime_error("generate_audio_from_csv: no 'u_<i>' columns found");

    VecD time = mat.col(t_col);
    int mid_index = static_cast<int>(pos_cols.size()) / 2;
    VecD position = mat.col(pos_cols[mid_index]);

    // Prepare signal: handle NaNs, remove DC, resample, filter, fade and normalize
    // Replace NaNs in source position with zeros (CSV reader should usually not produce NaNs)
    for (int i = 0; i < position.size(); ++i) if (std::isnan(position(i))) position(i) = 0.0;
    // remove DC baseline before resampling
    remove_mean_inplace(position);

    int sample_rate = 44100;
    double duration = time(time.size() - 1) - time(0);
    if (duration <= 0.0) throw std::runtime_error("generate_audio_from_csv: invalid duration");
    int n_samples = static_cast<int>(std::max(1.0, duration * sample_rate));
    VecD new_data = resample_linear(time, position, n_samples);

    // remove any residual DC and apply gentle low-pass smoothing to reduce high-frequency interpolation noise
    remove_mean_inplace(new_data);
    // cutoff set to 9000 Hz (gentle smoothing) to reduce harshness from interpolation
    lowpass_onepole_inplace(new_data, sample_rate, 9000.0);
    // apply short fades to remove clicks at boundaries
    apply_fade_in_out(new_data, sample_rate, 8.0); // 8 ms fades
    // finally normalize to full-scale and convert to PCM16
    normalize_inplace(new_data);
    std::vector<int16_t> pcm = float_to_int16(new_data);

    fs::path out_dir = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots";
    fs::create_directories(out_dir);
    std::string output_path = output_path_in.empty() ? (out_dir / "string_middle.wav").string() : output_path_in;
    write_wav_pcm16(output_path, sample_rate, pcm);
    std::cout << "Audio generated (string middle): " << output_path << "\n";
    return output_path;
}

// -----------------------------
// Variant A: adjustable lowpass / bypass
// -----------------------------
std::string generate_audio_variant_A(const std::string &csv_path_in, const std::string &output_path_in, double cutoff_hz, bool apply_lowpass) {
    std::string csv_path = csv_path_in;
    if (csv_path.empty()) {
        fs::path p = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots" / "string_positions.csv";
        csv_path = p.string();
    }
    if (!fs::exists(csv_path)) throw std::runtime_error("CSV file not found: " + csv_path);

    std::vector<std::string> headers;
    MatD mat = csv_read_numeric(csv_path, headers);
    int t_col = -1; std::vector<int> pos_cols;
    for (size_t j = 0; j < headers.size(); ++j) {
        if (headers[j] == "t") t_col = static_cast<int>(j);
        if (!headers[j].empty() && headers[j].rfind("u_", 0) == 0) pos_cols.push_back(static_cast<int>(j));
    }
    if (t_col == -1) throw std::runtime_error("generate_audio_variant_A: 't' column not found");
    if (pos_cols.empty()) throw std::runtime_error("generate_audio_variant_A: no 'u_<i>' columns found");

    VecD time = mat.col(t_col);
    int mid_index = static_cast<int>(pos_cols.size()) / 2;
    VecD position = mat.col(pos_cols[mid_index]);

    for (int i = 0; i < position.size(); ++i) if (std::isnan(position(i))) position(i) = 0.0;
    remove_mean_inplace(position);

    int sample_rate = 44100;
    double duration = time(time.size() - 1) - time(0);
    if (duration <= 0.0) throw std::runtime_error("generate_audio_variant_A: invalid duration");
    int n_samples = static_cast<int>(std::max(1.0, duration * sample_rate));
    VecD new_data = resample_linear(time, position, n_samples);

    // Optionally apply lowpass (if apply_lowpass==false skip)
    if (apply_lowpass && cutoff_hz > 0.0) lowpass_onepole_inplace(new_data, sample_rate, cutoff_hz);
    apply_fade_in_out(new_data, sample_rate, 8.0);
    normalize_inplace(new_data);
    std::vector<int16_t> pcm = float_to_int16(new_data);

    fs::path out_dir = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots";
    fs::create_directories(out_dir);
    std::string output_path = output_path_in.empty() ? (out_dir / "string_middle_variantA.wav").string() : output_path_in;
    write_wav_pcm16(output_path, sample_rate, pcm);
    std::cout << "Audio generated (Variant A): " << output_path << "\n";
    return output_path;
}

// -----------------------------
// Helper: read PCM16 WAV RMS
// -----------------------------
double read_wav_pcm16_rms(const std::string &wav_path) {
    try {
        std::ifstream ifs(wav_path, std::ios::binary);
        if (!ifs) return -1.0;
        // read header and search for 'data' chunk
        char buf[12]; ifs.read(buf, 12);
        if (ifs.gcount() < 12) return -1.0;
        // scan chunks
        while (!ifs.eof()) {
            char id[4]; ifs.read(id, 4); if (ifs.gcount() < 4) return -1.0;
            uint32_t chunk_size = 0; ifs.read(reinterpret_cast<char *>(&chunk_size), 4);
            // little endian on disk; chunk_size read as raw bytes into uint32_t—this is fine on little-endian host
            std::string sid(id, 4);
            if (sid == "data") {
                // read samples
                uint32_t bytes = chunk_size;
                if (bytes == 0) return -1.0;
                uint32_t n_samples = bytes / 2; // 2 bytes per sample (mono assumed)
                double sumsq = 0.0;
                for (uint32_t i = 0; i < n_samples; ++i) {
                    int16_t s = 0; ifs.read(reinterpret_cast<char *>(&s), 2);
                    double d = static_cast<double>(s) / 32767.0;
                    sumsq += d * d;
                }
                double rms = std::sqrt(sumsq / static_cast<double>(n_samples));
                return rms;
            } else {
                // skip chunk
                ifs.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
            }
        }
    } catch (...) {
        return -1.0;
    }
    return -1.0;
}

// -----------------------------
// Variant B: RMS normalization to target_rms (or infer)
// -----------------------------
std::string generate_audio_variant_B(const std::string &csv_path_in, const std::string &output_path_in, double target_rms) {
    std::string csv_path = csv_path_in;
    if (csv_path.empty()) {
        fs::path p = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots" / "string_positions.csv";
        csv_path = p.string();
    }
    if (!fs::exists(csv_path)) throw std::runtime_error("CSV file not found: " + csv_path);

    // try to find a Python reference WAV if target_rms <= 0
    double ref_rms = -1.0;
    if (target_rms <= 0.0) {
        std::vector<fs::path> cand = {
            fs::path("comparar") / "string_middle.wav",
            fs::path("results") / "plots" / "string_middle.wav",
            fs::path(__FILE__).parent_path().parent_path() / "results" / "plots" / "string_middle.wav",
        };
        for (auto &p : cand) {
            if (fs::exists(p)) { ref_rms = read_wav_pcm16_rms(p.string()); if (ref_rms > 0.0) break; }
        }
    } else ref_rms = target_rms;

    // fallback: if no ref RMS found, leave RMS scaling to peak normalization after processing

    std::vector<std::string> headers;
    MatD mat = csv_read_numeric(csv_path, headers);
    int t_col = -1; std::vector<int> pos_cols;
    for (size_t j = 0; j < headers.size(); ++j) {
        if (headers[j] == "t") t_col = static_cast<int>(j);
        if (!headers[j].empty() && headers[j].rfind("u_", 0) == 0) pos_cols.push_back(static_cast<int>(j));
    }
    if (t_col == -1) throw std::runtime_error("generate_audio_variant_B: 't' column not found");
    if (pos_cols.empty()) throw std::runtime_error("generate_audio_variant_B: no 'u_<i>' columns found");

    VecD time = mat.col(t_col);
    int mid_index = static_cast<int>(pos_cols.size()) / 2;
    VecD position = mat.col(pos_cols[mid_index]);
    for (int i = 0; i < position.size(); ++i) if (std::isnan(position(i))) position(i) = 0.0;
    remove_mean_inplace(position);

    int sample_rate = 44100;
    double duration = time(time.size() - 1) - time(0);
    if (duration <= 0.0) throw std::runtime_error("generate_audio_variant_B: invalid duration");
    int n_samples = static_cast<int>(std::max(1.0, duration * sample_rate));
    VecD new_data = resample_linear(time, position, n_samples);
    remove_mean_inplace(new_data);
    lowpass_onepole_inplace(new_data, sample_rate, 9000.0);
    apply_fade_in_out(new_data, sample_rate, 8.0);

    // RMS normalization: compute source RMS and scale to ref_rms if available
    double src_sumsq = 0.0; int src_n = 0;
    for (int i = 0; i < new_data.size(); ++i) { double x = new_data(i); src_sumsq += x * x; ++src_n; }
    double src_rms = src_n > 0 ? std::sqrt(src_sumsq / src_n) : 0.0;
    if (ref_rms > 0.0 && src_rms > 0.0) {
        double scale = ref_rms / src_rms;
        new_data *= scale;
    }

    // final peak normalization if wanted (keep same peak normalisation as before to avoid clipping)
    normalize_inplace(new_data);
    std::vector<int16_t> pcm = float_to_int16(new_data);

    fs::path out_dir = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots";
    fs::create_directories(out_dir);
    std::string output_path = output_path_in.empty() ? (out_dir / "string_middle_variantB.wav").string() : output_path_in;
    write_wav_pcm16(output_path, sample_rate, pcm);
    std::cout << "Audio generated (Variant B - RMS): " << output_path << " (ref_rms=" << ref_rms << ")\n";
    return output_path;
}

void generate_multiple_positions_audio(const std::string &csv_path_in) {
    std::string csv_path = csv_path_in;
    if (csv_path.empty()) {
        fs::path p = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots" / "string_positions.csv";
        csv_path = p.string();
    }
    if (!fs::exists(csv_path)) throw std::runtime_error("CSV file not found: " + csv_path);

    std::vector<std::string> headers;
    MatD mat = csv_read_numeric(csv_path, headers);
    int t_col = -1;
    std::vector<int> pos_cols;
    for (size_t j = 0; j < headers.size(); ++j) {
        if (headers[j] == "t") t_col = static_cast<int>(j);
        if (!headers[j].empty() && headers[j].rfind("u_", 0) == 0) pos_cols.push_back(static_cast<int>(j));
    }
    if (t_col == -1) throw std::runtime_error("generate_multiple_positions_audio: 't' column not found");
    if (pos_cols.empty()) throw std::runtime_error("generate_multiple_positions_audio: no 'u_<i>' columns found");

    VecD time = mat.col(t_col);
    int total_points = static_cast<int>(pos_cols.size());
    std::vector<std::pair<std::string,int>> positions_to_test = {
        {"debut", 5},
        {"quart", total_points / 4},
        {"milieu", total_points / 2},
        {"trois_quarts", 3 * total_points / 4},
        {"fin", std::max(0, total_points - 6)}
    };

    int sample_rate = 44100;
    double duration = time(time.size()-1) - time(0);
    if (duration <= 0.0) throw std::runtime_error("generate_multiple_positions_audio: invalid duration");
    int n_samples = static_cast<int>(std::max(1.0, duration * sample_rate));

    fs::path out_dir = fs::path(__FILE__).parent_path().parent_path() / "results" / "plots";
    fs::create_directories(out_dir);
    int generated = 0;
    for (auto &pp : positions_to_test) {
        std::string name = pp.first;
        int idx = pp.second;
        std::string col_name = "u_" + std::to_string(idx);
        // find header index
        int col_index = -1;
        for (size_t j = 0; j < headers.size(); ++j) if (headers[j] == col_name) { col_index = static_cast<int>(j); break; }
        if (col_index == -1) {
            std::cerr << "Column " << col_name << " not found in CSV — skipping.\n";
            continue;
        }
    VecD position = mat.col(col_index);
    // sanitize and preprocess
    for (int i = 0; i < position.size(); ++i) if (std::isnan(position(i))) position(i) = 0.0;
    remove_mean_inplace(position);
    VecD new_data = resample_linear(time, position, n_samples);
    remove_mean_inplace(new_data);
    lowpass_onepole_inplace(new_data, sample_rate, 9000.0);
    apply_fade_in_out(new_data, sample_rate, 8.0);
    normalize_inplace(new_data);
    std::vector<int16_t> pcm = float_to_int16(new_data);
    std::string outpath = (out_dir / ("string_" + name + ".wav")).string();
    write_wav_pcm16(outpath, sample_rate, pcm);
    std::cout << "Audio generated for position " << name << " (point " << idx << "): " << outpath << "\n";
        ++generated;
    }
    std::cout << "\n" << generated << " audio files generated.\n";
}

} // namespace
