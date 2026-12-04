// qengine/pricer.hpp — abstract pricing interfaces.
//
// Every numerical method (closed form, PDE, Monte Carlo, tree) implements the
// same virtual `price` call, so they are interchangeable in benchmarks,
// stress tests and the Python layer.
#pragma once

#include <string>

#include "qengine/option.hpp"
#include "qengine/types.hpp"

namespace qe {

class Pricer {
public:
    virtual ~Pricer() = default;
    virtual PricingResult price(const Option& option, const MarketData& market) const = 0;
    virtual std::string name() const = 0;
};

class MultiAssetPricer {
public:
    virtual ~MultiAssetPricer() = default;
    virtual PricingResult price(const BasketOption& option, const MultiAssetMarket& market) const = 0;
    virtual std::string name() const = 0;
};

}  // namespace qe
