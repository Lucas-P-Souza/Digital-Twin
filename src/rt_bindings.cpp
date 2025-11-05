// Minimal pybind11 binding stubs for RT simulator control
// These functions are placeholders and intentionally lightweight: they do
// not implement the RT loop yet. They provide the Python-facing API described
// in the RT migration plan and header.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "../include/rt_bindings.h"

namespace py = pybind11;

// Simple in-memory placeholders for state
static bool g_running = false;
static RtConfig g_cfg = {48000.0, 256, true};
static uint64_t g_underruns = 0;

bool rt_start(const RtConfig &cfg) {
    // placeholder: record config, mark running
    g_cfg = cfg;
    g_running = true;
    g_underruns = 0;
    return true;
}

void rt_stop() {
    g_running = false;
}

bool rt_press_event(const RtPressEvent &ev) {
    if (!g_running) return false;
    // In a real impl we'd enqueue into a lock-free ring buffer here
    // For now we accept valid events and return true
    if (ev.node == UINT32_MAX) return false;
    return true;
}

size_t rt_read_audio_block(float *dest, size_t n_samples) {
    if (!g_running) return 0;
    // fill with zeros as placeholder
    for (size_t i = 0; i < n_samples; ++i) dest[i] = 0.0f;
    return n_samples;
}

RtMetrics rt_get_metrics() {
    RtMetrics m{};
    m.median_latency_ms = 0.0;
    m.p99_latency_ms = 0.0;
    m.jitter_ms = 0.0;
    m.underruns = g_underruns;
    m.cpu_percent = 0.0;
    return m;
}

PYBIND11_MODULE(dt_rt, m) {
    m.doc() = "RT control bindings (stubs) for dt_timeint migration";

    // Export RtPressEvent
    py::class_<RtPressEvent>(m, "RtPressEvent")
        .def(py::init<>())
        .def_readwrite("node", &RtPressEvent::node)
        .def_readwrite("pressed", &RtPressEvent::pressed)
        .def_readwrite("pressure_level", &RtPressEvent::pressure_level)
        .def_readwrite("timestamp", &RtPressEvent::timestamp);

    // Export RtConfig
    py::class_<RtConfig>(m, "RtConfig")
        .def(py::init<>())
        .def_readwrite("sample_rate", &RtConfig::sample_rate)
        .def_readwrite("block_size", &RtConfig::block_size)
        .def_readwrite("use_local_damping", &RtConfig::use_local_damping);

    // Export RtMetrics as simple dict-like type
    py::class_<RtMetrics>(m, "RtMetrics")
        .def(py::init<>())
        .def_readwrite("median_latency_ms", &RtMetrics::median_latency_ms)
        .def_readwrite("p99_latency_ms", &RtMetrics::p99_latency_ms)
        .def_readwrite("jitter_ms", &RtMetrics::jitter_ms)
        .def_readwrite("underruns", &RtMetrics::underruns)
        .def_readwrite("cpu_percent", &RtMetrics::cpu_percent);

    m.def("rt_start", [](const RtConfig &cfg) {
        return rt_start(cfg);
    }, "Start RT simulator (stub)", py::arg("cfg"));

    m.def("rt_stop", []() { rt_stop(); }, "Stop RT simulator (stub)");

    m.def("rt_press_event", [](const RtPressEvent &ev) {
        return rt_press_event(ev);
    }, "Send press event (stub)", py::arg("ev"));

    m.def("rt_read_audio_block", [](py::array_t<float, py::array::c_style | py::array::forcecast> dest) {
        auto buf = dest.mutable_unchecked<1>();
        size_t n = buf.shape(0);
        // call impl
        std::vector<float> tmp(n);
        size_t written = rt_read_audio_block(tmp.data(), n);
        for (size_t i = 0; i < written; ++i) buf(i) = tmp[i];
        return (size_t)written;
    }, "Read next audio block (stub)", py::arg("dest"));

    m.def("rt_get_metrics", []() {
        return rt_get_metrics();
    }, "Get runtime metrics (stub)");
}
