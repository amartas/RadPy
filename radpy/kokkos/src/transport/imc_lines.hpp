#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>
#include "imc_geometry.hpp"
#include "radpy_imc.h"

// Functions for the transport of radiation through lines.  The IMC kernel
// and the functions that make the line tables use the same functions, so the
// weight of a line in a table is the weight that the kernel computes

namespace radpy {

// Sobolev optical depth of a line (Sobolev 1960, for a homologous flow),
//     tau = (n_lower - n_upper g_lower / g_upper) kappa c t,
// where kappa is the frequency integral of the cross section divided by the
// rest frequency, and weight_ratio is g_lower / g_upper.  The second term is
// the stimulated emission, from the number density of the upper level.  A
// line with an inverted population has tau = 0.  The function also gives
// 1 - exp(-tau), with tau limited to 700 in the exponential.
//
// The arithmetic uses 32 bits.  The kernel computes this optical depth for
// each line that it examines, and consumer GPUs are much faster in 32 bits.
// The 32-bit type changes the probability of a sample by approximately 1e-7
// divided by the stimulated emission correction 1 - n_upper g_lower /
// (n_lower g_upper)
KOKKOS_INLINE_FUNCTION float line_depth(float lower_level_density, float upper_level_density,
                                        float weight_ratio, float kappa, float c_t,
                                        float &one_minus_exp) {
    float tau = (lower_level_density - upper_level_density * weight_ratio) * (kappa * c_t);
    tau = tau > 0.0f ? tau : 0.0f;
    one_minus_exp = -Kokkos::expm1(-(tau < 700.0f ? tau : 700.0f));
    return tau;
}

// Probability that a line photon escapes from its resonance region,
// (1 - exp(-tau)) / tau (Castor 1970)
KOKKOS_INLINE_FUNCTION float line_escape_probability(float tau, float one_minus_exp) {
    return tau > 1e-6f ? one_minus_exp / tau : 1.0f - 0.5f * tau;
}

// Goes through the items first, first + step, ... (not `end`) and returns the
// first item at which the sum of the weights reaches `target`.  If rounding
// keeps the sum below `target`, the function returns the last item with a
// weight above zero, or -1 when no item has a weight above zero.
// weight_before is the sum of the weights before the item
template <class Weight>
KOKKOS_INLINE_FUNCTION int64_t first_item_reaching(int64_t first, int64_t end, int64_t step,
                                                   float target, Weight weight,
                                                   float &weight_before) {
    float weight_sum = 0.0f;
    int64_t item_found = -1;
    weight_before = 0.0f;
    for (int64_t item = first; item != end; item += step) {
        const float item_weight = weight(item);
        if (!(item_weight > 0.0f)) continue;
        item_found = item;
        weight_before = weight_sum;
        weight_sum += item_weight;
        if (weight_sum >= target) break;
    }
    return item_found;
}

// Selects one entry of the range `range` of range_start with the weight sum
// `target`, and subtracts the weights before that entry from `target`.  With
// from_top, the function goes through the range from its last entry
template <class Weight>
KOKKOS_INLINE_FUNCTION int64_t select_in_range(const int64_t *range_start, int64_t range,
                                               bool from_top, float &target, Weight weight) {
    float weight_before;
    const int64_t entry =
        from_top ? first_item_reaching(range_start[range + 1] - 1, range_start[range] - 1, -1,
                                       target, weight, weight_before)
                 : first_item_reaching(range_start[range], range_start[range + 1], 1, target,
                                       weight, weight_before);
    target -= weight_before;
    return entry;
}

// Sum of the weights of the items of a segment in a cell
KOKKOS_INLINE_FUNCTION float segment_weight(const ImcLineSelection &selection, int64_t cell,
                                            int64_t segment) {
    const float *super_weight = selection.super_weight + cell * selection.n_super;
    float total = 0.0f;
    for (int64_t super = selection.segment_start[segment];
         super < selection.segment_start[segment + 1]; ++super)
        total += super_weight[super];
    return total;
}

// Selects an item of a segment in a cell with a probability in proportion to
// item_weight(item), from the uniform random number `uniform`.
// segment_total is segment_weight of the segment.  The function goes down
// through the sums of the super-blocks and the blocks, and then through the
// 32 or fewer items of one block.  For uniform > 0.5, it goes through each
// level from the top with 1 - uniform, so the longest search has half the
// length.  Returns -1 when the segment has no weight
template <class ItemWeight>
KOKKOS_INLINE_FUNCTION int64_t select_item(const ImcLineSelection &selection, int64_t cell,
                                           int64_t segment, float segment_total, double uniform,
                                           ItemWeight item_weight) {
    if (!(segment_total > 0.0f)) return -1;
    const float *super_weight = selection.super_weight + cell * selection.n_super;
    const float *block_weight = selection.block_weight + cell * selection.n_blocks;
    const bool from_top = uniform > 0.5;
    float target = (float)(from_top ? 1.0 - uniform : uniform) * segment_total;
    const int64_t super = select_in_range(selection.segment_start, segment, from_top, target,
                                          [&](int64_t entry) { return super_weight[entry]; });
    if (super < 0) return -1;
    const int64_t block = select_in_range(selection.super_start, super, from_top, target,
                                          [&](int64_t entry) { return block_weight[entry]; });
    if (block < 0) return -1;
    return select_in_range(selection.block_start, block, from_top, target, item_weight);
}

// Tells for each line of a search if the line is a resonance of the cell.  A
// search goes through the lines in the sequence of their index, up or down.
// The resonances of a cell are in the same sequence, so the struct moves one
// position in the resonance row for each resonance that the search finds
struct ResonanceOfCell {
    const int32_t *resonance_line;
    int64_t row_first;
    int64_t n_row;
    bool search_down;
    int64_t position = 0;
    bool started = false;

    KOKKOS_INLINE_FUNCTION bool operator()(int64_t line) {
        if (!started) {
            const int64_t n_before = count_below(resonance_line, row_first, n_row,
                                                 (int32_t)(search_down ? line + 1 : line));
            position = row_first + (search_down ? n_before - 1 : n_before);
            started = true;
        }
        const int64_t position_end = search_down ? row_first - 1 : row_first + n_row;
        if (position == position_end || resonance_line[position] != line) return false;
        position += search_down ? -1 : 1;
        return true;
    }
};

} // namespace radpy
