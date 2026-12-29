#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>

namespace radpy {

KOKKOS_INLINE_FUNCTION uint32_t multiply_high_32(uint32_t factor_1, uint32_t factor_2) {
    return (uint32_t)(((uint64_t)factor_1 * (uint64_t)factor_2) >> 32);
}

// Uniform random number in [0, 1) from Philox4x32-10 (Salmon et al. 2011)
// with the counter (offset, 0, 0, 0) and the key (seed low, seed high).  The
// function maps the first output word to [0, 1) in the same way as the rand
// function of Triton
KOKKOS_INLINE_FUNCTION double philox_uniform(uint64_t seed, uint32_t offset) {
    uint32_t counter_0 = offset, counter_1 = 0u, counter_2 = 0u, counter_3 = 0u;
    uint32_t key_0 = (uint32_t)(seed & 0xffffffffu);
    uint32_t key_1 = (uint32_t)((seed >> 32) & 0xffffffffu);
    for (int round = 0; round < 10; ++round) {
        const uint32_t previous_0 = counter_0, previous_2 = counter_2;
        counter_0 = multiply_high_32(0xCD9E8D57u, previous_2) ^ counter_1 ^ key_0;
        counter_2 = multiply_high_32(0xD2511F53u, previous_0) ^ counter_3 ^ key_1;
        counter_1 = 0xCD9E8D57u * previous_2;
        counter_3 = 0xD2511F53u * previous_0;
        key_0 += 0x9E3779B9u;
        key_1 += 0xBB67AE85u;
    }
    int32_t word = (int32_t)counter_0;
    word = (word < 0) ? (-word - 1) : word;
    return (double)((float)word * 4.6566127342e-10f);
}

} // namespace radpy
