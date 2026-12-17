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

#include <gtest/gtest.h>
#include <map>
#include <vector>

#include <tlib/ttm.h>

#include "gtest_aux.h"
#include "ttm_reference.h"

using namespace tlib::ttm;
namespace gt = tlib::gtest;

namespace {

template<unsigned c>
inline unsigned case_of(unsigned rank, unsigned q, std::size_t const* pia)
{
    return detail::is_case<c>(rank, q, pia) ? c : 0u;
}

// Runs mtm_rm and mtm_cm of the cases 1 to 7 for every shape, layout, contraction mode and layout of B of one order
// and compares C with the naive reference. A and B hold distinct values, so a transposed B or a wrong leading
// dimension changes C. The map records which cases the order covers.
template<class T, unsigned rank>
void check_mtm(std::map<unsigned,unsigned>& covered)
{
    auto const shapes  = gt::generate_shapes<std::size_t,rank>(std::vector<std::size_t>(rank,2u), std::vector<std::size_t>(rank, rank < 3u ? 4u : 2u));
    auto const layouts = gt::generate_permutations<std::size_t,rank>();

    for(auto const& na : shapes)
    for(auto const& pia : layouts){
        auto const wa = detail::generate_strides(na, pia);
        auto const a  = gt::random_values<T>(gt::product(na), 1u);
        for(unsigned q = 1u; q <= rank; ++q){
            auto const pi = pia.data();
            auto const c = case_of<1>(rank,q,pi) + case_of<2>(rank,q,pi) + case_of<3>(rank,q,pi) + case_of<4>(rank,q,pi)
                         + case_of<5>(rank,q,pi) + case_of<6>(rank,q,pi) + case_of<7>(rank,q,pi) + case_of<8>(rank,q,pi);
            ++covered[c];
            if(c == 8u)
                continue;

            auto const nb = gt::indices_t{na[q-1]*2u + 1u, na[q-1]};
            auto nc = na;
            nc[q-1] = nb[0];
            auto const wc = detail::generate_strides(nc, pia);

            for(auto const& pib : {gt::indices_t{1u,2u}, gt::indices_t{2u,1u}}){
                auto const b = gt::random_values<T>(gt::product(nb), 2u);
                auto got  = std::vector<T>(gt::product(nc), T(-7));
                auto want = got;
                gt::ttm_naive<T>(q, na, wa, a.data(), nb, pib, b, nc, wc, want.data());
                if(pib[0] == 1u) detail::mtm_cm<T>(q, rank, a.data(), na.data(), pia.data(), b.data(), nb.data(), got.data(), nc.data());
                else             detail::mtm_rm<T>(q, rank, a.data(), na.data(), pia.data(), b.data(), nb.data(), got.data(), nc.data());
                auto message = std::string{};
                EXPECT_TRUE(gt::close_to(got, want, message)) << message << ", case " << c << ", q=" << q << ", B " << (pib[0]==1u ? "column" : "row") << "-major";
            }
        }
    }
}

template<class T>
void check_all_cases()
{
    auto covered = std::map<unsigned,unsigned>{};
    check_mtm<T,1u>(covered);
    check_mtm<T,2u>(covered);
    check_mtm<T,3u>(covered);
    check_mtm<T,4u>(covered);
    for(unsigned c = 1u; c <= 8u; ++c)
        EXPECT_GT(covered[c], 0u) << "case " << c << " is not covered";
}

} // namespace

// p=1 is case 1, p=2 gives the cases 2 to 5 and p>=3 the cases 6 and 7, each for B row- and column-major
TEST(MatrixTimesMatrix, Cases1To7Double) { check_all_cases<double>(); }
TEST(MatrixTimesMatrix, Cases1To7Float)  { check_all_cases<float>();  }

// Case 8 has no single BLAS call: ttm runs it through the plan with both slicing policies
TEST(MatrixTimesMatrix, Case8)
{
    for(auto q : {2u, 3u})
    {
        auto const na = gt::indices_t{3u,4u,5u,2u};
        auto const nb = gt::indices_t{na[q-1]+2u, na[q-1]};
        auto nc = na;
        nc[q-1] = nb[0];
        auto const a = gt::random_values<double>(gt::product(na), 3u);
        auto covered = 0u;
        for(auto const& pia : gt::generate_permutations<std::size_t,4u>()){
            if(!detail::is_case<8>(4u, q, pia.data()))
                continue;
            ++covered;
            auto const wa = detail::generate_strides(na, pia);
            auto const wc = detail::generate_strides(nc, pia);
            for(auto const& pib : {gt::indices_t{1u,2u}, gt::indices_t{2u,1u}}){
                auto const b = gt::random_values<double>(gt::product(nb), 4u);
                auto want = std::vector<double>(gt::product(nc), -7.0);
                gt::ttm_naive<double>(q, na, wa, a.data(), nb, pib, b, nc, wc, want.data());
                for(auto slices : {true, false}){
                    auto got = std::vector<double>(gt::product(nc), -7.0);
                    if(slices) ttm(parallel_policy::sequential, slicing_policy::slice,     fusion_policy::none, q, 4u, a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), pib.data(), got.data(), nc.data(), wc.data());
                    else       ttm(parallel_policy::sequential, slicing_policy::subtensor, fusion_policy::none, q, 4u, a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), pib.data(), got.data(), nc.data(), wc.data());
                    auto message = std::string{};
                    EXPECT_TRUE(gt::close_to(got, want, message)) << message << ", q=" << q;
                }
            }
        }
        EXPECT_GT(covered, 0u);
    }
}
