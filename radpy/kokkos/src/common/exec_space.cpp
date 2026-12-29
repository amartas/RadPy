#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include "exec_space.hpp"
#include "radpy_common.h"

namespace radpy {

// Each thread reads the error of its own call
static thread_local std::string g_error;
static std::unordered_map<void *, std::unique_ptr<ExecSpace>> g_execs;
// Two or more host threads can ask for the instances of their streams at the
// same time
static std::mutex g_execs_mutex;

void set_last_error(const std::string &message) { g_error = message; }

ExecSpace &exec_for(void *stream) {
    std::lock_guard<std::mutex> lock(g_execs_mutex);
    auto it = g_execs.find(stream);
    if (it != g_execs.end()) return *it->second;
    std::unique_ptr<ExecSpace> inst;
#ifdef KOKKOS_ENABLE_CUDA
    if (stream == nullptr) {
        inst.reset(new ExecSpace());
    } else {
        inst.reset(new ExecSpace(reinterpret_cast<cudaStream_t>(stream)));
        // The constructor of a Kokkos instance clears the counter buffers of
        // its reductions and scans with cudaMemset, which is asynchronous on
        // the default stream of CUDA.  A stream from torch is a non-blocking
        // stream, so CUDA gives no sequence to that clear and the first
        // kernels on the stream.  The wait puts the clear before all kernels
        // of the instance
        cudaError_t error = cudaDeviceSynchronize();
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("cudaDeviceSynchronize failed: ")
                                     + cudaGetErrorString(error));
    }
#else
    inst.reset(new ExecSpace());
#endif
    ExecSpace &ref = *inst;
    g_execs.emplace(stream, std::move(inst));
    return ref;
}

} // namespace radpy

extern "C" {

int radpy_init(int device_id) {
    try {
        if (Kokkos::is_initialized()) return 0;
        Kokkos::InitializationSettings settings;
        settings.set_device_id(device_id);
        settings.set_disable_warnings(true);
        Kokkos::initialize(settings);
        return 0;
    } catch (const std::exception &error) {
        radpy::set_last_error(error.what());
        return -1;
    }
}

void radpy_finalize(void) {
    radpy::g_execs.clear();
    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize();
}

const char *radpy_last_error(void) { return radpy::g_error.c_str(); }

int radpy_work_float_is_f64(void) {
#ifdef RADPY_IMC_WF64
    return 1;
#else
    return 0;
#endif
}

} // extern "C"
