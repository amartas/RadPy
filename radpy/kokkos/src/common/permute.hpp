#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"

namespace radpy {

using PositionView = Kokkos::View<int64_t *, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using LiveView = Kokkos::View<int8_t *, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// Moves the row i of a field with n_components values in each row to the row
// new_position(i).  field_copy is work memory for one copy of the field
template <class Value, int n_components>
inline void permute_field(const ExecSpace &exec, Value *field, int64_t n_rows,
                          const PositionView &new_position, void *field_copy) {
    if (field == nullptr) return;
    Value *copy = reinterpret_cast<Value *>(field_copy);
    Kokkos::parallel_for(
        "radpy_permute_gather", RangePolicy(exec, 0, n_rows), KOKKOS_LAMBDA(const int64_t i) {
            const int64_t j = new_position(i);
            for (int k = 0; k < n_components; ++k)
                copy[j * n_components + k] = field[i * n_components + k];
        });
    Kokkos::parallel_for(
        "radpy_permute_copy", RangePolicy(exec, 0, n_rows), KOKKOS_LAMBDA(const int64_t i) {
            for (int k = 0; k < n_components; ++k)
                field[i * n_components + k] = copy[i * n_components + k];
        });
}

} // namespace radpy
