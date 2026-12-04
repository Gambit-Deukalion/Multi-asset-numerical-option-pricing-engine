// qengine/option.hpp — the instrument hierarchy.
//
// Pricers never switch on concrete types for the payoff: they call the virtual
// interface below (payoff, kink_points, exercise_style, barrier).  New payoffs
// can be added by deriving from Option without touching any pricer.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "qengine/types.hpp"

namespace qe {

struct BarrierSpec {
    BarrierType type;
    double level;
    bool is_up() const { return type == BarrierType::UpAndOut || type == BarrierType::UpAndIn; }
    bool is_knock_out() const {
        return type == BarrierType::UpAndOut || type == BarrierType::DownAndOut;
    }
    /// The knock-out/knock-in twin with the same direction.
    BarrierType twin() const {
        switch (type) {
            case BarrierType::UpAndOut: return BarrierType::UpAndIn;
            case BarrierType::UpAndIn: return BarrierType::UpAndOut;
            case BarrierType::DownAndOut: return BarrierType::DownAndIn;
            default: return BarrierType::DownAndOut;
        }
    }
    /// True if `spot` is already on the wrong side of the barrier.
    bool breached(double spot) const { return is_up() ? spot >= level : spot <= level; }
};

/// Single-underlying option.
class Option {
public:
    Option(OptionType type, double strike, double maturity)
        : type_(type), strike_(strike), maturity_(maturity) {
        if (!(strike > 0.0)) throw std::invalid_argument("Option: strike must be > 0");
        if (!(maturity > 0.0)) throw std::invalid_argument("Option: maturity must be > 0");
    }
    virtual ~Option() = default;

    OptionType type() const { return type_; }
    double strike() const { return strike_; }
    double maturity() const { return maturity_; }

    /// Intrinsic / terminal payoff as a function of the underlying price.
    virtual double payoff(double s) const { return std::max(phi(type_) * (s - strike_), 0.0); }
    /// Prices where the payoff is non-smooth (used for cell-averaging in the PDE solver).
    virtual std::vector<double> kink_points() const { return {strike_}; }
    virtual ExerciseStyle exercise_style() const = 0;
    /// Non-null for path-dependent barrier contracts.
    virtual const BarrierSpec* barrier() const { return nullptr; }
    virtual std::string name() const = 0;

private:
    OptionType type_;
    double strike_;
    double maturity_;
};

class EuropeanOption final : public Option {
public:
    using Option::Option;
    ExerciseStyle exercise_style() const override { return ExerciseStyle::European; }
    std::string name() const override { return "European"; }
};

class AmericanOption final : public Option {
public:
    using Option::Option;
    ExerciseStyle exercise_style() const override { return ExerciseStyle::American; }
    std::string name() const override { return "American"; }
};

/// European-exercise, continuously monitored, zero-rebate single barrier option.
class BarrierOption final : public Option {
public:
    BarrierOption(OptionType type, double strike, double maturity, BarrierType btype, double level)
        : Option(type, strike, maturity), barrier_{btype, level} {
        if (!(level > 0.0)) throw std::invalid_argument("BarrierOption: barrier must be > 0");
    }
    ExerciseStyle exercise_style() const override { return ExerciseStyle::European; }
    const BarrierSpec* barrier() const override { return &barrier_; }
    std::string name() const override { return "Barrier"; }

private:
    BarrierSpec barrier_;
};

/// Arithmetic basket option on d assets: payoff = max(phi (sum_i w_i S_i - K), 0).
class BasketOption {
public:
    BasketOption(OptionType type, double strike, double maturity, std::vector<double> weights,
                 ExerciseStyle style = ExerciseStyle::European)
        : type_(type), strike_(strike), maturity_(maturity), weights_(std::move(weights)),
          style_(style) {
        if (!(strike > 0.0) || !(maturity > 0.0))
            throw std::invalid_argument("BasketOption: strike and maturity must be > 0");
        if (weights_.empty()) throw std::invalid_argument("BasketOption: weights must be non-empty");
        for (double w : weights_)
            if (!(w > 0.0)) throw std::invalid_argument("BasketOption: weights must be > 0");
    }

    OptionType type() const { return type_; }
    double strike() const { return strike_; }
    double maturity() const { return maturity_; }
    ExerciseStyle exercise_style() const { return style_; }
    const std::vector<double>& weights() const { return weights_; }
    std::size_t dim() const { return weights_.size(); }

    double basket_value(const double* s) const {
        double b = 0.0;
        for (std::size_t i = 0; i < weights_.size(); ++i) b += weights_[i] * s[i];
        return b;
    }
    double payoff(const double* s) const {
        return std::max(phi(type_) * (basket_value(s) - strike_), 0.0);
    }

private:
    OptionType type_;
    double strike_;
    double maturity_;
    std::vector<double> weights_;
    ExerciseStyle style_;
};

}  // namespace qe
