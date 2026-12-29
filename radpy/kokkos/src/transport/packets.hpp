#pragma once
#include <cstdint>
#include <stdexcept>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "permute.hpp"
#include "radpy_packets.h"

// Permutation and compaction of a packet table.  The compaction keeps the
// live packets at the start of the arrays, so a substep does no work for the
// other packets

namespace radpy {

// Moves the row i of each packet field to the row new_position(i)
inline void permute_packets(const ExecSpace &exec, const TransportPackets &packets,
                            int64_t n_packets, const PositionView &new_position,
                            void *field_copy) {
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
    permute_field<int8_t, 1>(exec, packets.diffusion_pending, n_packets, new_position,
                             field_copy);
}

// Row of each of the first n_active packets after a stable partition into
// the live packets and then the others.  live_rule(i) is true for a live
// packet: the caller supplies the rule, because each transport method has
// its own.  The function fills new_position (a view of the work memory) and
// returns the number of live packets.  When that number is zero or n_active,
// the packets are in their sequence, and new_position is not complete
template <class LiveRule>
int64_t partition_live(const ExecSpace &exec, const TransportScratch &scratch, int64_t n_active,
                       const LiveRule &live_rule, PositionView &new_position) {
    if (scratch.capacity < n_active || scratch.new_position == nullptr || scratch.is_live == nullptr
        || scratch.field_copy == nullptr)
        throw std::runtime_error("The work memory of the compaction is too small.");
    new_position = PositionView(scratch.new_position, n_active);
    const PositionView position = new_position;
    LiveView is_live(scratch.is_live, n_active);
    int64_t n_live = 0;
    Kokkos::parallel_scan(
        "radpy_packets_live_scan", RangePolicy(exec, 0, n_active),
        KOKKOS_LAMBDA(const int64_t i, int64_t &n_live_before, const bool is_final) {
            const bool live = live_rule(i);
            if (is_final) {
                position(i) = n_live_before;
                is_live(i) = live ? 1 : 0;
            }
            n_live_before += live ? 1 : 0;
        },
        n_live);
    if (n_live == n_active || n_live == 0) return n_live;
    // position(i) holds the number of live packets before i.  A packet that
    // is not live goes after all live packets, in its initial sequence
    Kokkos::parallel_for(
        "radpy_packets_new_position", RangePolicy(exec, 0, n_active),
        KOKKOS_LAMBDA(const int64_t i) {
            position(i) = is_live(i) ? position(i) : n_live + (i - position(i));
        });
    return n_live;
}

} // namespace radpy
