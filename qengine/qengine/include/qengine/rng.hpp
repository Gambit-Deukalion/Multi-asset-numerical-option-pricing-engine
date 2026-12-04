// qengine/rng.hpp — random-number generators behind a virtual interface.
//
// Deterministic across platforms (we do not use std::normal_distribution, whose
// output differs between standard libraries), which makes tests and regression
// numbers reproducible.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>

#include "qengine/types.hpp"

namespace qe {

inline std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/// Source of i.i.d. N(0,1) draws.
class NormalGenerator {
public:
    virtual ~NormalGenerator() = default;
    virtual double next() = 0;
    virtual void fill(double* out, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) out[i] = next();
    }
};

/// xoshiro256++ uniform stream + Box–Muller transform.
class Xoshiro256Normal final : public NormalGenerator {
public:
    explicit Xoshiro256Normal(std::uint64_t seed) {
        std::uint64_t s = seed;
        for (auto& w : s_) w = splitmix64(s);
    }
    double next() override {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double u1 = 1.0 - uniform();  // (0, 1]
        const double u2 = uniform();
        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = 2.0 * kPi * u2;
        spare_ = radius * std::sin(angle);
        has_spare_ = true;
        return radius * std::cos(angle);
    }
    double uniform() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t next_u64() {
        const std::uint64_t result = rotl(s_[0] + s_[3], 23) + s_[0];
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }
    std::uint64_t s_[4];
    bool has_spare_ = false;
    double spare_ = 0.0;
};

/// std::mt19937_64 + std::normal_distribution (reference implementation / cross-check).
class MersenneNormal final : public NormalGenerator {
public:
    explicit MersenneNormal(std::uint64_t seed) : eng_(seed) {}
    double next() override { return dist_(eng_); }

private:
    std::mt19937_64 eng_;
    std::normal_distribution<double> dist_{0.0, 1.0};
};

/// Statistically independent stream for work-block `block` of a run seeded with `seed`.
/// Using per-block seeds makes results independent of the number of threads.
inline std::uint64_t block_seed(std::uint64_t seed, std::uint64_t block) {
    std::uint64_t s = seed ^ (0xD1B54A32D192ED03ULL * (block + 1));
    splitmix64(s);
    return splitmix64(s);
}

}  // namespace qe
