#pragma once

// Simple header declaring the RT bindings API (stubs) for pybind11
// The real implementation lives in src/rt_bindings.cpp and will expose
// functions to control the RT simulator from Python.

#include <cstdint>
#include <vector>

struct RtPressEvent {
    uint32_t node;
    bool pressed;
    double pressure_level;
    double timestamp; // monotonic clock
};

struct RtMetrics {
    double median_latency_ms;
    double p99_latency_ms;
    double jitter_ms;
    uint64_t underruns;
    double cpu_percent;
};

// Config structure used at start
struct RtConfig {
    double sample_rate; // e.g. 48000.0
    uint32_t block_size; // e.g. 256
    bool use_local_damping;
    // future fields: audio device name, thread priorities, etc.
};

// Forward declarations for C++ API (implementations in src/rt_bindings.cpp)
bool rt_start(const RtConfig &cfg);
void rt_stop();

bool rt_press_event(const RtPressEvent &ev);

// Read next audio block (interleaved float32) into caller-provided buffer.
// Returns number of frames written (should equal block_size when available)
size_t rt_read_audio_block(float *dest, size_t n_samples);

RtMetrics rt_get_metrics();
