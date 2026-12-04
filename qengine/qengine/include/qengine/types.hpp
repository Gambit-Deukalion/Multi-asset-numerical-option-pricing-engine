// qengine/types.hpp — fundamental value types shared by every module.
#pragma once

#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace qe {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;

enum class OptionType { Call = 0, Put = 1 };
enum class ExerciseStyle { European = 0, American = 1 };
enum class BarrierType { UpAndOut = 0, UpAndIn = 1, DownAndOut = 2, DownAndIn = 3 };

/// +1 for calls, -1 for puts (the "phi" of Haug's formulas).
inline double phi(OptionType t) { return t == OptionType::Call ? 1.0 : -1.0; }

/// Black–Scholes market: dS = (r - q) S dt + sigma S dW under the risk-neutral measure Q.
struct MarketData {
    double spot = 100.0;
    double rate = 0.05;      // continuously compounded risk-free rate r
    double dividend = 0.0;   // continuous dividend yield q
    double vol = 0.20;       // flat volatility sigma

    void validate() const {
        if (!(spot > 0.0)) throw std::invalid_argument("MarketData: spot must be > 0");
        if (!(vol > 0.0)) throw std::invalid_argument("MarketData: vol must be > 0");
        if (!std::isfinite(rate) || !std::isfinite(dividend))
            throw std::invalid_argument("MarketData: rate/dividend must be finite");
    }
};

/// d correlated GBM assets sharing one risk-free rate.
struct MultiAssetMarket {
    std::vector<double> spots;
    std::vector<double> vols;
    std::vector<double> dividends;
    std::vector<double> correlation;  // row-major d x d, symmetric positive definite, unit diagonal
    double rate = 0.05;

    std::size_t dim() const { return spots.size(); }

    void validate() const {
        const std::size_t d = spots.size();
        if (d == 0) throw std::invalid_argument("MultiAssetMarket: need at least one asset");
        if (vols.size() != d || dividends.size() != d)
            throw std::invalid_argument("MultiAssetMarket: spots/vols/dividends size mismatch");
        if (correlation.size() != d * d)
            throw std::invalid_argument("MultiAssetMarket: correlation must be d x d (row-major)");
        for (std::size_t i = 0; i < d; ++i) {
            if (!(spots[i] > 0.0) || !(vols[i] > 0.0))
                throw std::invalid_argument("MultiAssetMarket: spots and vols must be > 0");
            if (std::abs(correlation[i * d + i] - 1.0) > 1e-12)
                throw std::invalid_argument("MultiAssetMarket: correlation diagonal must be 1");
            for (std::size_t j = 0; j < i; ++j)
                if (std::abs(correlation[i * d + j] - correlation[j * d + i]) > 1e-12)
                    throw std::invalid_argument("MultiAssetMarket: correlation must be symmetric");
        }
    }
};

/// Output of every pricer. Unavailable quantities are NaN.
struct PricingResult {
    double price = kNaN;
    double std_error = 0.0;   // Monte Carlo standard error (0 for deterministic methods)
    double delta = kNaN;
    double gamma = kNaN;
    double theta = kNaN;      // dV/dt (calendar time), per year
    double elapsed_ms = 0.0;
    std::map<std::string, double> diagnostics;
};

}  // namespace qe
