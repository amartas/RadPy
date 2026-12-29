#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"

namespace radpy {

using TeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>;
using TeamMember = TeamPolicy::member_type;

// A pass over segments (for example the lines of a (cell, bin) pair) uses one
// vector range of 32 lanes for each segment and kSegmentsPerTeam segments for
// each team.  Segments with fewer than kNarrowSegment items on average use
// one thread each.  Segments with more than kWideSegment items on average
// use a full team each
static constexpr int kSegmentsPerTeam = 4;
static constexpr int kSegmentLanes = 32;
static constexpr int64_t kNarrowSegment = 32;
static constexpr int64_t kWideSegment = 512;

inline TeamPolicy segment_policy(const ExecSpace &exec, int64_t n_segments) {
    return TeamPolicy(exec, (n_segments + kSegmentsPerTeam - 1) / kSegmentsPerTeam,
                      kSegmentsPerTeam, kSegmentLanes);
}

} // namespace radpy
