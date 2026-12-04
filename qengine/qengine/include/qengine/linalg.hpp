// qengine/linalg.hpp — the small dense / banded linear algebra the engine needs.
#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

namespace qe::linalg {

/// LU factorisation of a tridiagonal matrix (Thomas algorithm).
/// The Crank–Nicolson matrix is constant in time, so we factor once and re-solve cheaply.
/// Arrays are length n; sub[0] and sup[n-1] are ignored.
class TridiagonalLU {
public:
    void factor(const std::vector<double>& sub, const std::vector<double>& diag,
                const std::vector<double>& sup) {
        n_ = diag.size();
        if (n_ == 0 || sub.size() != n_ || sup.size() != n_)
            throw std::invalid_argument("TridiagonalLU: inconsistent sizes");
        sub_ = sub;
        cp_.assign(n_, 0.0);
        inv_.assign(n_, 0.0);
        if (diag[0] == 0.0) throw std::runtime_error("TridiagonalLU: zero pivot");
        inv_[0] = 1.0 / diag[0];
        cp_[0] = sup[0] * inv_[0];
        for (std::size_t i = 1; i < n_; ++i) {
            const double den = diag[i] - sub[i] * cp_[i - 1];
            if (den == 0.0) throw std::runtime_error("TridiagonalLU: zero pivot");
            inv_[i] = 1.0 / den;
            cp_[i] = sup[i] * inv_[i];
        }
    }

    void solve(const std::vector<double>& rhs, std::vector<double>& x) const {
        x.resize(n_);
        x[0] = rhs[0] * inv_[0];
        for (std::size_t i = 1; i < n_; ++i) x[i] = (rhs[i] - sub_[i] * x[i - 1]) * inv_[i];
        for (std::size_t i = n_ - 1; i-- > 0;) x[i] -= cp_[i] * x[i + 1];
    }

private:
    std::size_t n_ = 0;
    std::vector<double> sub_, cp_, inv_;
};

/// In-place Cholesky A = L L^T on the lower triangle of a row-major n x n matrix.
/// Returns false if A is not (numerically) positive definite. Upper triangle is zeroed.
inline bool cholesky_inplace(std::vector<double>& a, int n) {
    for (int j = 0; j < n; ++j) {
        double s = a[j * n + j];
        for (int k = 0; k < j; ++k) s -= a[j * n + k] * a[j * n + k];
        if (!(s > 0.0)) return false;
        const double ljj = std::sqrt(s);
        a[j * n + j] = ljj;
        for (int i = j + 1; i < n; ++i) {
            double t = a[i * n + j];
            for (int k = 0; k < j; ++k) t -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = t / ljj;
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) a[i * n + j] = 0.0;
    return true;
}

inline std::vector<double> cholesky_lower(std::vector<double> a, int n) {
    if (!cholesky_inplace(a, n))
        throw std::invalid_argument("cholesky: matrix is not positive definite");
    return a;
}

/// Solve A x = b for symmetric positive (semi-)definite A via Cholesky, adding a tiny
/// ridge if the normal equations are numerically singular (e.g. few in-the-money paths).
inline std::vector<double> solve_spd(const std::vector<double>& A, const std::vector<double>& b,
                                     int n) {
    double tr = 0.0;
    for (int i = 0; i < n; ++i) tr += A[i * n + i];
    const double scale = tr > 0.0 ? tr / n : 1.0;
    double ridge = 0.0;
    for (int attempt = 0; attempt < 8; ++attempt) {
        std::vector<double> L = A;
        for (int i = 0; i < n; ++i) L[i * n + i] += ridge * scale;
        if (cholesky_inplace(L, n)) {
            std::vector<double> y(n), x(n);
            for (int i = 0; i < n; ++i) {
                double s = b[i];
                for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
                y[i] = s / L[i * n + i];
            }
            for (int i = n - 1; i >= 0; --i) {
                double s = y[i];
                for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
                x[i] = s / L[i * n + i];
            }
            return x;
        }
        ridge = (ridge == 0.0) ? 1e-12 : ridge * 100.0;
    }
    throw std::runtime_error("solve_spd: normal equations are singular");
}

}  // namespace qe::linalg
