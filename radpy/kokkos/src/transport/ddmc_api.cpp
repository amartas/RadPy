#include <cstdint>
#include <stdexcept>
#include <vector>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "packets.hpp"
#include "diffusion_boundary.hpp"
#include "ddmc_kernel.hpp"
#include "radpy_ddmc.h"

namespace radpy {

static void check_tables(const DdmcTables &tables) {
    if (tables.geometry != DDMC_GEOMETRY_SPHERICAL_1D)
        throw std::runtime_error("The DDMC kernel has no code for this mesh class.");
    if (tables.n_faces < 1 || tables.n_faces > TRANSPORT_N_FACES)
        throw std::runtime_error("The number of faces of the DDMC tables is not valid.");
}

static void launch_entry(const ExecSpace &exec, const DdmcTables &tables,
                         const TransportPackets &packets, int64_t n_packets) {
    if (n_packets <= 0) return;
    DdmcEntry entry{tables, packets};
    Kokkos::parallel_for("radpy_ddmc_entry", RangePolicy(exec, 0, n_packets), entry);
}

static void launch_substep(const ExecSpace &exec, const DdmcTables &tables,
                           const TransportPackets &packets, const DdmcExits &exits,
                           int64_t n_packets, uint64_t seed, const double *supplied_random) {
    if (n_packets <= 0) return;
    DdmcSubstep substep{tables, packets, exits, n_packets, seed, supplied_random};
    Kokkos::parallel_for("radpy_ddmc_substep", RangePolicy(exec, 0, n_packets), substep);
}

static void launch_exit(const ExecSpace &exec, const DdmcTables &tables,
                        const TransportPackets &packets, const DdmcExits &exits,
                        int64_t n_packets, double dt, double t_start, uint64_t seed,
                        const double *supplied_random) {
    if (n_packets <= 0) return;
    DdmcExit exit_transform{tables, packets, exits, n_packets, dt, t_start, seed,
                            supplied_random};
    Kokkos::parallel_for("radpy_ddmc_exit", RangePolicy(exec, 0, n_packets), exit_transform);
}

struct DdmcLiveRule {
    const float *t_remaining;
    const int32_t *idx;
    const float *t_escape;
    const int8_t *exit_kind;
    float t_eps;

    KOKKOS_INLINE_FUNCTION bool operator()(const int64_t i) const {
        return ddmc_is_live(t_remaining[i], idx[i], t_escape[i], exit_kind[i], t_eps);
    }
};

// Stable partition of the first n_active packets into the live packets and
// then the others.  The work arrays of the pass move with the packets.
// Returns the number of live packets
static int64_t compact(const ExecSpace &exec, const TransportPackets &packets,
                       const DdmcExits &exits, const TransportScratch &scratch, int64_t n_active,
                       double t_eps) {
    if (n_active <= 0) return 0;
    const DdmcLiveRule live_rule{packets.t_remaining, packets.idx, packets.t_escape,
                                 exits.exit_kind, (float)t_eps};
    PositionView new_position;
    const int64_t n_live = partition_live(exec, scratch, n_active, live_rule, new_position);
    if (n_live == n_active || n_live == 0) return n_live;
    permute_packets(exec, packets, n_active, new_position, scratch.field_copy);
    permute_field<int8_t, 1>(exec, exits.exit_kind, n_active, new_position, scratch.field_copy);
    permute_field<int8_t, 1>(exec, exits.exit_face, n_active, new_position, scratch.field_copy);
    return n_live;
}

// State of one pool in a pass
struct DdmcPoolState {
    ExecSpace *exec;
    DdmcTables tables;
    const TransportPackets *packets;
    const DdmcExits *exits;
    const TransportScratch *scratch;
    int64_t n_packets;
    int64_t n_active;
    int64_t n_substeps;
    uint64_t seed;
    bool stopped_at_limit;
    bool drained;
};

// One pass of one pool: the entry, the substep loop, and the exit transforms
static void run_pool(DdmcPoolState &pool, double dt, double t_start, int64_t max_substeps,
                     int64_t compact_every, int64_t drain_stop_count) {
    const double t_eps = pool.tables.t_eps;
    launch_entry(*pool.exec, pool.tables, *pool.packets, pool.n_packets);
    pool.n_active = compact(*pool.exec, *pool.packets, *pool.exits, *pool.scratch,
                            pool.n_packets, t_eps);
    pool.n_substeps = 0;
    pool.stopped_at_limit = false;
    pool.drained = false;
    while (pool.n_active > 0) {
        if (pool.n_substeps >= max_substeps) {
            pool.stopped_at_limit = true;
            break;
        }
        launch_substep(*pool.exec, pool.tables, *pool.packets, *pool.exits, pool.n_active,
                       pool.seed + (uint64_t)pool.n_substeps, nullptr);
        pool.n_substeps += 1;
        if ((pool.n_substeps % compact_every) == 0) {
            pool.n_active = compact(*pool.exec, *pool.packets, *pool.exits, *pool.scratch,
                                    pool.n_active, t_eps);
            // A few packets in cells with a very large number of events for
            // each time step would hold the pass.  They go to the census
            if (pool.n_active > 0 && pool.n_active <= drain_stop_count) {
                pool.drained = true;
                break;
            }
        }
    }
    launch_exit(*pool.exec, pool.tables, *pool.packets, *pool.exits, pool.n_packets, dt, t_start,
                pool.seed + kDdmcExitSeedOffset, nullptr);
    // The caller frees the scratch memory and reads the packets after the
    // call, so all kernels of the pool must be complete at this time
    pool.exec->fence("radpy_ddmc_pool_end");
}

} // namespace radpy

extern "C" {

int ddmc_entry(const DdmcTables *tables, const TransportPackets *packets, int64_t n_packets,
               void *stream) {
    return radpy::guarded(-1, [&]() {
        radpy::check_tables(*tables);
        radpy::launch_entry(radpy::exec_for(stream), *tables, *packets, n_packets);
        return 0;
    });
}

int ddmc_substep(const DdmcTables *tables, const TransportPackets *packets,
                 const DdmcExits *exits, int64_t n_packets, int64_t random_seed,
                 int64_t substep_index, const double *supplied_random, void *stream) {
    return radpy::guarded(-1, [&]() {
        radpy::check_tables(*tables);
        radpy::launch_substep(radpy::exec_for(stream), *tables, *packets, *exits, n_packets,
                              (uint64_t)(random_seed + substep_index), supplied_random);
        return 0;
    });
}

int ddmc_exit(const DdmcTables *tables, const TransportPackets *packets, const DdmcExits *exits,
              int64_t n_packets, double dt, double t_start, int64_t random_seed,
              const double *supplied_random, void *stream) {
    return radpy::guarded(-1, [&]() {
        radpy::check_tables(*tables);
        radpy::launch_exit(radpy::exec_for(stream), *tables, *packets, *exits, n_packets, dt,
                           t_start, (uint64_t)random_seed + radpy::kDdmcExitSeedOffset,
                           supplied_random);
        return 0;
    });
}

int64_t ddmc_compact(const TransportPackets *packets, const DdmcExits *exits,
                     const TransportScratch *scratch, int64_t n_active, double t_eps,
                     void *stream) {
    return radpy::guarded((int64_t)-1, [&]() {
        return radpy::compact(radpy::exec_for(stream), *packets, *exits, *scratch, n_active,
                              t_eps);
    });
}

int ddmc_propagate(int64_t n_pools, const DdmcPool *pools, DdmcPoolResult *results, double dt,
                   double t_start, int64_t max_substeps, int64_t compact_every,
                   int64_t drain_stop_count) {
    return radpy::guarded(-1, [&]() {
        if (compact_every < 1) throw std::runtime_error("compact_every must be 1 or more.");
        std::vector<radpy::DdmcPoolState> states((size_t)n_pools);
        for (int64_t k = 0; k < n_pools; ++k) {
            radpy::DdmcPoolState &state = states[(size_t)k];
            radpy::check_tables(*pools[k].tables);
            state.exec = &radpy::exec_for(pools[k].stream);
            state.tables = *pools[k].tables;
            state.packets = pools[k].packets;
            state.exits = pools[k].exits;
            state.scratch = pools[k].scratch;
            state.n_packets = pools[k].n_packets;
            state.seed = (uint64_t)pools[k].random_seed;
        }
        radpy::for_each_pool(n_pools, [&](int64_t k) {
            radpy::run_pool(states[(size_t)k], dt, t_start, max_substeps, compact_every,
                            drain_stop_count);
        });
        for (int64_t k = 0; k < n_pools; ++k) {
            results[k].n_substeps = states[(size_t)k].n_substeps;
            results[k].n_active = states[(size_t)k].n_active;
            results[k].stopped_at_limit = states[(size_t)k].stopped_at_limit ? 1 : 0;
            results[k].drained = states[(size_t)k].drained ? 1 : 0;
        }
        return 0;
    });
}

int diffusion_densmore_coefficient(int64_t n_values, const double *width,
                                   const double *alpha_abs, const double *alpha_scat,
                                   const double *fleck_factor, double extrapolation_distance,
                                   double *coefficient) {
    return radpy::guarded(-1, [&]() {
        for (int64_t i = 0; i < n_values; ++i)
            coefficient[i] = radpy::densmore_coefficient(width[i], alpha_abs[i], alpha_scat[i],
                                                         fleck_factor[i],
                                                         extrapolation_distance);
        return 0;
    });
}

} // extern "C"
