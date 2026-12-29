#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>

namespace radpy {

// Number of the entries of values[first : first + n] that are less than x
template <class Entry, class Value>
KOKKOS_INLINE_FUNCTION int64_t count_below(const Entry *values, int64_t first,
                                           int64_t n_entries, Value value) {
    int64_t low = 0;
    int64_t high = n_entries;
    while (low < high) {
        const int64_t middle = (low + high) / 2;
        if (values[first + middle] < value) low = middle + 1;
        else high = middle;
    }
    return low;
}

} // namespace radpy
