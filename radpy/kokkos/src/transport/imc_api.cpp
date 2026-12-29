#include <cstdint>
#include <stdexcept>
#include <vector>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "permute.hpp"
#include "imc_kernel.hpp"
#include "radpy_imc.h"

namespace radpy {

// Calls the kernel variant of one mesh class and one gamma-ray flag for the
// line flags
template <bool GAMMA, int32_t GEOMETRY>
static void dispatch_lines(const ExecSpace &exec, const ImcTables &tables,
                           const ImcPackets &packets, int64_t n_packets, uint64_t seed,
                           const double *supplied_random) {
    const bool downbranching = tables.line_downbranching != 0;
    const bool line_resonance = tables.line_resonance != 0;
    if (line_resonance && packets.resonance_line == nullptr)
        throw std::runtime_error("The line resonances need the packet field resonance_line.");
    if (downbranching && line_resonance)
        launch_substep<GAMMA, true, true, GEOMETRY>(exec, tables, packets, n_packets, seed,
                                                    supplied_random);
    else if (downbranching)
        launch_substep<GAMMA, true, false, GEOMETRY>(exec, tables, packets, n_packets, seed,
                                                     supplied_random);
    else if (line_resonance)
        launch_substep<GAMMA, false, true, GEOMETRY>(exec, tables, packets, n_packets, seed,
                                                     supplied_random);
    else
        launch_substep<GAMMA, false, false, GEOMETRY>(exec, tables, packets, n_packets, seed,
                                                      supplied_random);
}

// Calls the kernel variant of one mesh class for the gamma-ray flag
template <int32_t GEOMETRY>
static void dispatch_gamma(const ExecSpace &exec, const ImcTables &tables,
                           const ImcPackets &packets, int64_t n_packets, uint64_t seed,
                           const double *supplied_random) {
    if (tables.has_gamma != 0)
        dispatch_lines<true, GEOMETRY>(exec, tables, packets, n_packets, seed, supplied_random);
    else
        dispatch_lines<false, GEOMETRY>(exec, tables, packets, n_packets, seed, supplied_random);
}

// Calls the kernel variant for the mesh class and for the gamma-ray flag
static void dispatch_substep(const ExecSpace &exec, const ImcTables &tables,
                             const ImcPackets &packets, int64_t n_packets, uint64_t seed,
                             const double *supplied_random) {
    switch (tables.geometry) {
    case IMC_GEOMETRY_SPHERICAL_1D:
        dispatch_gamma<IMC_GEOMETRY_SPHERICAL_1D>(exec, tables, packets, n_packets, seed,
                                                  supplied_random);
        break;
    case IMC_GEOMETRY_SPHERICAL_2D:
        dispatch_gamma<IMC_GEOMETRY_SPHERICAL_2D>(exec, tables, packets, n_packets, seed,
                                                  supplied_random);
        break;
    case IMC_GEOMETRY_SPHERICAL_3D:
        dispatch_gamma<IMC_GEOMETRY_SPHERICAL_3D>(exec, tables, packets, n_packets, seed,
                                                  supplied_random);
        break;
    default:
        throw std::runtime_error("The IMC kernel has no code for this mesh class.");
    }
}

static void permute_packets(const ExecSpace &exec, const ImcPackets &packets, int64_t n_packets,
                            const PositionView &new_position, void *field_copy) {
    permute_field<double, 3>(exec, packets.X, n_packets, new_position, field_copy);
    permute_field<double, 3>(exec, packets.D, n_packets, new_position, field_copy);
    permute_field<float, 1>(exec, packets.nu, n_packets, new_position, field_copy);
    permute_field<double, 1>(exec, packets.E, n_packets, new_position, field_copy);
    permute_field<int32_t, 1>(exec, packets.idx, n_packets, new_position, field_copy);
    permute_field<float, 1>(exec, packets.tau_remaining, n_packets, new_position, field_copy);
    permute_field<float, 1>(exec, packets.t_remaining, n_packets, new_position, field_copy);
    permute_field<float, 1>(exec, packets.t_escape, n_packets, new_position, field_copy);
    permute_field<int8_t, 1>(exec, packets.gamma, n_packets, new_position, field_copy);
    permute_field<int32_t, 1>(exec, packets.resonance_line, n_packets, new_position, field_copy);
}

// Stable partition of the first n_active packets into the live packets and
// then the others.  A live packet is in the mesh and has time in the step.
// Returns the number of live packets
static int64_t compact(const ExecSpace &exec, const ImcPackets &packets, const ImcScratch &scratch,
                       int64_t n_active, double t_eps) {
    if (n_active <= 0) return 0;
    if (scratch.capacity < n_active || scratch.new_position == nullptr || scratch.is_live == nullptr
        || scratch.field_copy == nullptr)
        throw std::runtime_error("The work memory of the compaction is too small.");
    PositionView new_position(scratch.new_position, n_active);
    LiveView is_live(scratch.is_live, n_active);
    const float *t_remaining = packets.t_remaining;
    const int32_t *idx = packets.idx;
    const float *t_escape = packets.t_escape;
    const float t_eps_f32 = (float)t_eps;
    int64_t n_live = 0;
    Kokkos::parallel_scan(
        "radpy_imc_live_scan", RangePolicy(exec, 0, n_active),
        KOKKOS_LAMBDA(const int64_t i, int64_t &n_live_before, const bool is_final) {
            const bool live = (t_remaining[i] > t_eps_f32) && (idx[i] >= 0)
                              && (t_escape[i] != t_escape[i]);
            if (is_final) {
                new_position(i) = n_live_before;
                is_live(i) = live ? 1 : 0;
            }
            n_live_before += live ? 1 : 0;
        },
        n_live);
    if (n_live == n_active || n_live == 0) return n_live;
    // new_position(i) holds the number of live packets before i.  A packet
    // that is not live goes after all live packets, in its initial sequence
    Kokkos::parallel_for(
        "radpy_imc_new_position", RangePolicy(exec, 0, n_active),
        KOKKOS_LAMBDA(const int64_t i) {
            new_position(i) = is_live(i) ? new_position(i)
                                         : n_live + (i - new_position(i));
        });
    permute_packets(exec, packets, n_active, new_position, scratch.field_copy);
    return n_live;
}

static bool any_gamma(const ExecSpace &exec, const ImcPackets &packets, int64_t n_packets) {
    if (n_packets <= 0) return false;
    const int8_t *gamma = packets.gamma;
    int64_t n_gamma = 0;
    Kokkos::parallel_reduce(
        "radpy_imc_any_gamma", RangePolicy(exec, 0, n_packets),
        KOKKOS_LAMBDA(const int64_t i, int64_t &count) { count += gamma[i] != 0 ? 1 : 0; },
        n_gamma);
    return n_gamma > 0;
}

// Observer time of the packets that escaped in this call.  An observer at a
// large distance in the direction D receives a packet that escaped at the
// position X at the time t - X.D / c, relative to a packet from the origin
static void set_observer_time(const ExecSpace &exec, const ImcPackets &packets, int64_t n_packets,
                              double dt, double t_start, double c_light) {
    if (n_packets <= 0) return;
    const double *X = packets.X;
    const double *D = packets.D;
    const int32_t *idx = packets.idx;
    const float *t_remaining = packets.t_remaining;
    float *t_escape = packets.t_escape;
    Kokkos::parallel_for(
        "radpy_imc_observer_time", RangePolicy(exec, 0, n_packets),
        KOKKOS_LAMBDA(const int64_t i) {
            const bool escaped_now = (idx[i] == -2) && (t_escape[i] == 0.0f);
            const double t_in_step = dt - (double)t_remaining[i];
            const double X_dot_D = X[3 * i] * D[3 * i] + X[3 * i + 1] * D[3 * i + 1]
                                   + X[3 * i + 2] * D[3 * i + 2];
            const double delay = -X_dot_D / c_light;
            if (escaped_now) t_escape[i] = (float)(t_start + t_in_step + delay);
        });
}

// State of one pool in the substep loop
struct PoolState {
    ExecSpace *exec;
    ImcTables tables;
    const ImcPackets *packets;
    const ImcScratch *scratch;
    int64_t n_packets;
    int64_t n_active;
    int64_t n_substeps;
    uint64_t seed;
    bool has_gamma;
};

// The substep loop of one pool.  The compaction keeps the live packets at
// the start of the arrays, so a substep does no work for the other packets
static void run_pool(PoolState &pool, double dt, double t_start, int64_t max_substeps,
                     int64_t compact_every) {
    const double t_eps = pool.tables.t_eps;
    pool.n_active = compact(*pool.exec, *pool.packets, *pool.scratch, pool.n_packets, t_eps);
    pool.has_gamma = any_gamma(*pool.exec, *pool.packets, pool.n_active);
    pool.tables.has_gamma = pool.has_gamma ? 1 : 0;
    int64_t n_substeps = 0;
    while (pool.n_active > 0 && n_substeps < max_substeps) {
        dispatch_substep(*pool.exec, pool.tables, *pool.packets, pool.n_active,
                         pool.seed + (uint64_t)n_substeps, nullptr);
        n_substeps += 1;
        if ((n_substeps % compact_every) == 0)
            pool.n_active = compact(*pool.exec, *pool.packets, *pool.scratch, pool.n_active,
                                    t_eps);
    }
    pool.n_substeps = n_substeps;
    set_observer_time(*pool.exec, *pool.packets, pool.n_packets, dt, t_start,
                      pool.tables.c_light);
    // The caller frees the scratch memory and reads the packets after the
    // call, so all kernels of the pool must be complete at this time
    pool.exec->fence("radpy_imc_pool_end");
}

} // namespace radpy

extern "C" {

int imc_substep(const ImcTables *tables, const ImcPackets *packets, int64_t n_packets,
                int64_t random_seed, int64_t substep_index, const double *supplied_random,
                void *stream) {
    return radpy::guarded(-1, [&]() {
        if (n_packets <= 0) return 0;
        radpy::dispatch_substep(radpy::exec_for(stream), *tables, *packets, n_packets,
                                (uint64_t)(random_seed + substep_index), supplied_random);
        return 0;
    });
}

int64_t imc_compact(const ImcPackets *packets, const ImcScratch *scratch, int64_t n_active,
                    double t_eps, void *stream) {
    return radpy::guarded((int64_t)-1, [&]() {
        return radpy::compact(radpy::exec_for(stream), *packets, *scratch, n_active, t_eps);
    });
}

int imc_propagate(int64_t n_pools, const ImcPool *pools, ImcPoolResult *results, double dt,
                  double t_start, int64_t max_substeps, int64_t compact_every) {
    return radpy::guarded(-1, [&]() {
        if (compact_every < 1) throw std::runtime_error("compact_every must be 1 or more.");
        std::vector<radpy::PoolState> states((size_t)n_pools);
        for (int64_t k = 0; k < n_pools; ++k) {
            radpy::PoolState &state = states[(size_t)k];
            state.exec = &radpy::exec_for(pools[k].stream);
            state.tables = *pools[k].tables;
            state.packets = pools[k].packets;
            state.scratch = pools[k].scratch;
            state.n_packets = pools[k].n_packets;
            state.seed = (uint64_t)pools[k].random_seed;
        }
        radpy::for_each_pool(n_pools, [&](int64_t k) {
            radpy::run_pool(states[(size_t)k], dt, t_start, max_substeps, compact_every);
        });
        for (int64_t k = 0; k < n_pools; ++k) {
            results[k].n_substeps = states[(size_t)k].n_substeps;
            results[k].n_active = states[(size_t)k].n_active;
            results[k].has_gamma = states[(size_t)k].has_gamma ? 1 : 0;
        }
        return 0;
    });
}

} // extern "C"
