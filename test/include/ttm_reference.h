/*
 *   Copyright (C) 2024 Cem Bassoy (cem.bassoy@gmail.com)
 *
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU Lesser General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

// Naive reference for the mode-q tensor-times-matrix product with distinct values in A and B.
// A and C are addressed through their strides, so dense tensors and cut subtensors use the same code.

#include <algorithm>
#include <cmath>
#include <functional>
#include <type_traits>
#include <cstddef>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace tlib::gtest
{

using indices_t = std::vector<std::size_t>;

inline std::size_t product(indices_t const& n)
{
    return std::accumulate(n.begin(), n.end(), std::size_t{1}, std::multiplies<>());
}

/* @brief Values from 0.1 to 1.1 that differ from each other, so a wrong transpose or leading dimension shows */
template<class T>
inline std::vector<T> random_values(std::size_t n, unsigned seed)
{
    auto gen = std::mt19937(seed);
    auto dis = std::uniform_real_distribution<double>(0.1, 1.1);
    auto v = std::vector<T>(n);
    for(auto& x : v)
        x = T(dis(gen));
    return v;
}

/* @brief Element (j,l) of B with nb = (rows, columns), pib = (1,2) is column-major and (2,1) row-major */
template<class T>
inline T element_of_b(std::vector<T> const& b, indices_t const& nb, indices_t const& pib, std::size_t j, std::size_t l)
{
    return pib[0] == 1u ? b[j + l*nb[0]] : b[j*nb[1] + l];
}

/* @brief Computes C = A x_q B with three loops over the strides, a and c point to the first element of the (sub)tensors */
template<class T>
inline void ttm_naive(unsigned q, indices_t const& na, indices_t const& wa, T const* a,
                      indices_t const& nb, indices_t const& pib, std::vector<T> const& b,
                      indices_t const& nc, indices_t const& wc, T* c)
{
    auto const p = na.size();
    auto idx = indices_t(p, 0u);
    while(true){
        auto ja = std::size_t{0}, jc = std::size_t{0};
        for(std::size_t r = 0; r < p; ++r){
            jc += idx[r]*wc[r];
            if(r != q-1)
                ja += idx[r]*wa[r];
        }
        auto acc = 0.0;
        for(std::size_t l = 0; l < na[q-1]; ++l)
            acc += double(a[ja + l*wa[q-1]]) * double(element_of_b(b, nb, pib, idx[q-1], l));
        c[jc] = T(acc);

        std::size_t r = 0;
        for(; r < p; ++r){
            if(++idx[r] < nc[r])
                break;
            idx[r] = 0u;
        }
        if(r == p)
            break;
    }
}

/* @brief Compares all elements of two buffers, also those between the modes of a subtensor, which stay as they were */
template<class T>
inline bool close_to(std::vector<T> const& got, std::vector<T> const& want, std::string& message)
{
    if(got.size() != want.size()){
        message = "sizes differ";
        return false;
    }
    auto const tol = std::is_same_v<T,float> ? 1e-4 : 1e-11;
    for(std::size_t i = 0; i < got.size(); ++i){
        auto const g = double(got[i]), w = double(want[i]);
        if(!(std::abs(g-w) <= tol*std::max(1.0, std::abs(w)))){
            auto out = std::ostringstream{};
            out << "element " << i << " is " << g << ", the reference is " << w;
            message = out.str();
            return false;
        }
    }
    return true;
}

} // namespace tlib::gtest
