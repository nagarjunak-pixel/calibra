// Native C++20 (-O3) kernels for Calibra: paired bootstrap resampling driven by a counter-based
// SplitMix64 stream, and MinHash signatures for benchmark-contamination detection. The NumPy twins
// in calibra/kernels.py generate the identical random stream and sum in the identical order, so
// results are bit-exact across backends.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ULL;

// Stateless SplitMix64 finaliser (Steele, Lea & Flood 2014).
inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Counter-based stream: element c of the stream seeded with `seed`.
inline uint64_t stream(uint64_t seed, uint64_t counter) {
    return mix64(seed + (counter + 1ULL) * kGolden);
}

}  // namespace

extern "C" {

// For replicate r in [0, reps): mean over j in [0, n) of values[stream(seed, r*n + j) % n].
// Summation is strictly sequential in j (the NumPy twin uses cumsum, which is also sequential).
void calibra_bootstrap_means(
    const double* __restrict__ values,
    int64_t n,
    int64_t reps,
    uint64_t seed,
    double* __restrict__ out_means
) {
    const uint64_t un = static_cast<uint64_t>(n);
    for (int64_t r = 0; r < reps; ++r) {
        double acc = 0.0;
        const uint64_t base = static_cast<uint64_t>(r) * un;
        for (int64_t j = 0; j < n; ++j) {
            acc += values[stream(seed, base + static_cast<uint64_t>(j)) % un];
        }
        out_means[r] = acc / static_cast<double>(n);
    }
}

// Raw stream values (used by tests to pin the RNG contract across backends).
void calibra_stream(uint64_t seed, int64_t count, uint64_t* __restrict__ out) {
    for (int64_t c = 0; c < count; ++c) {
        out[c] = stream(seed, static_cast<uint64_t>(c));
    }
}

// MinHash: signature[d, k] = min over shingles s of doc d of mix64(hash[s] ^ seeds[k]).
// Documents with no shingles get UINT64_MAX in every slot.
void calibra_minhash(
    const uint64_t* __restrict__ shingle_hashes,
    const int64_t* __restrict__ offsets,
    int64_t n_docs,
    const uint64_t* __restrict__ seeds,
    int32_t num_perm,
    uint64_t* __restrict__ out
) {
    for (int64_t d = 0; d < n_docs; ++d) {
        uint64_t* sig = out + d * num_perm;
        for (int32_t k = 0; k < num_perm; ++k) {
            sig[k] = std::numeric_limits<uint64_t>::max();
        }
        for (int64_t s = offsets[d]; s < offsets[d + 1]; ++s) {
            const uint64_t h = shingle_hashes[s];
            for (int32_t k = 0; k < num_perm; ++k) {
                const uint64_t v = mix64(h ^ seeds[k]);
                if (v < sig[k]) {
                    sig[k] = v;
                }
            }
        }
    }
}

}  // extern "C"
