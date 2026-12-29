#pragma once
#include <cstdint>
#include <exception>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <Kokkos_Core.hpp>

namespace radpy {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using RangePolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<int64_t>>;

// The execution space instance of a CUDA stream.  The library keeps one
// instance for each stream, and a null stream gives the default instance
ExecSpace &exec_for(void *stream);

// Stores the message that radpy_last_error returns on this thread
void set_last_error(const std::string &message);

// Sets the CUDA device of the calling thread again when the scope ends.
// Kokkos makes the device of an instance current for its work and does not
// restore the device.  Without this struct, torch continues on the device of
// a different transport pool
struct CallerDevice {
#ifdef KOKKOS_ENABLE_CUDA
    int device = 0;
    CallerDevice() { cudaGetDevice(&device); }
    ~CallerDevice() { cudaSetDevice(device); }
#endif
};

// Runs fn(k) for each pool k.  Each pool has its own host thread when there
// are two or more pools.  Thus the compaction of one pool waits only for its
// own device
template <class Fn>
void for_each_pool(int64_t n_pools, Fn &&fn) {
    if (n_pools == 1) {
        fn(0);
        return;
    }
    std::vector<std::exception_ptr> errors((size_t)n_pools);
    std::vector<std::thread> threads;
    threads.reserve((size_t)n_pools);
    for (int64_t k = 0; k < n_pools; ++k)
        threads.emplace_back([&fn, &errors, k] {
            try {
                fn(k);
            } catch (...) {
                errors[(size_t)k] = std::current_exception();
            }
        });
    for (auto &thread : threads) thread.join();
    for (auto &error : errors)
        if (error) std::rethrow_exception(error);
}

// Runs a C entry point: restores the CUDA device of the caller and converts
// an exception to the error value and the error message
template <class Fn>
auto guarded(decltype(std::declval<Fn>()()) error_value, Fn &&fn)
    -> decltype(fn()) {
    try {
        CallerDevice keep;
        return fn();
    } catch (const std::exception &error) {
        set_last_error(error.what());
        return error_value;
    }
}

} // namespace radpy
