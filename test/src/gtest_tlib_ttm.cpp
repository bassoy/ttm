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

#include <tlib/ttm.h>
#include <gtest/gtest.h>
#include "gtest_aux.h"
#include "ttm_reference.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace tlib::ttm;
namespace gt = tlib::gtest;


// Calls the public ttm, or detail::ttm with extra arguments after the order p, e.g. the number of loop threads.
// B holds distinct values, a wrong transpose or leading dimension of B changes C.
template<class value_type, class execution_policy, class slicing_policy, class fusion_policy, class ... extra_t>
inline void call_ttm(unsigned q, unsigned p,
                     value_type const* a, gt::indices_t const& na, gt::indices_t const& wa, gt::indices_t const& pia,
                     std::vector<value_type> const& b, gt::indices_t const& nb, gt::indices_t const& pib,
                     value_type* c, gt::indices_t const& nc, gt::indices_t const& wc, extra_t ... extra)
{
    if constexpr (sizeof...(extra) == 0)
        ttm(execution_policy(), slicing_policy(), fusion_policy(), q, p,
            a, na.data(), wa.data(), pia.data(), b.data(), nb.data(), pib.data(), c, nc.data(), wc.data());
    else
        detail::ttm(execution_policy(), slicing_policy(), fusion_policy(), q, p, extra...,
            a, na.data(), wa.data(), pia.data(), b.data(), nb.data(), pib.data(), c, nc.data(), wc.data());
}

// Dense tensors: all shapes, layouts, contraction modes and layouts of B of one order against the naive reference
template<class value_type, class execution_policy, class slicing_policy, class fusion_policy, unsigned rank, class ... extra_t>
inline void check_tensor_times_matrix(const std::size_t init, const std::size_t steps, extra_t ... extra)
{
    auto const shapes  = gt::generate_shapes      <std::size_t,rank> (std::vector<std::size_t>(rank,init), std::vector<std::size_t>(rank,steps));
    auto const layouts = gt::generate_permutations<std::size_t,rank> ();

    for(auto const& na : shapes)
    {
        auto const a = gt::random_values<value_type>(gt::product(na), 11u);
        for(auto const& pia : layouts)
        {
            auto const wa = detail::generate_strides(na, pia);
            for(unsigned q = 1u; q <= rank; ++q)
            {
                auto const nb = gt::indices_t{na[q-1]*2u, na[q-1]};
                auto nc = na;
                nc[q-1] = nb[0];
                auto const wc = detail::generate_strides(nc, pia);

                for(auto const& pib : {gt::indices_t{2u,1u}, gt::indices_t{1u,2u}}){
                    auto const b = gt::random_values<value_type>(gt::product(nb), 12u);
                    auto want = std::vector<value_type>(gt::product(nc), value_type(-7));
                    auto got  = want;
                    gt::ttm_naive<value_type>(q, na, wa, a.data(), nb, pib, b, nc, wc, want.data());
                    call_ttm<value_type, execution_policy, slicing_policy, fusion_policy>(q, rank, a.data(), na, wa, pia, b, nb, pib, got.data(), nc, wc, extra...);
                    auto message = std::string{};
                    EXPECT_TRUE(gt::close_to(got, want, message)) << message << ", q=" << q << ", B " << (pib[0]==1u ? "column" : "row") << "-major";
                }
            }
        }
    }
}

// Subtensors that are contiguous but cut: A and C are random blocks of larger tensors, so the strides keep the gaps.
// The elements of the larger tensors outside the blocks must stay as they were.
template<class value_type, class execution_policy, class slicing_policy, class fusion_policy, unsigned rank>
inline void check_cut_subtensors(const std::size_t init, const std::size_t steps)
{
    auto const shapes  = gt::generate_shapes      <std::size_t,rank> (std::vector<std::size_t>(rank,init), std::vector<std::size_t>(rank,steps));
    auto const layouts = gt::generate_permutations<std::size_t,rank> ();
    auto gen = std::mt19937(5u);
    auto extra = [&gen](std::size_t n){ return std::size_t(gen() % 3u) + (n > 0u ? 0u : 0u); };   // 0, 1 or 2 more elements

    for(auto const& na : shapes)
    for(auto const& pia : layouts)
    for(unsigned q = 1u; q <= rank; ++q)
    for(auto trial = 0u; trial < 2u; ++trial)
    {
        auto const nb = gt::indices_t{na[q-1]*2u + 1u, na[q-1]};
        auto nc = na;
        nc[q-1] = nb[0];

        // the blocks sit inside larger tensors, offset and larger extents give the gaps
        auto big_a = na, big_c = nc, off_a = gt::indices_t(rank), off_c = gt::indices_t(rank);
        for(unsigned r = 0u; r < rank; ++r){
            auto const ea = extra(na[r]), ec = extra(nc[r]);
            big_a[r] += ea;  off_a[r] = ea == 0u ? 0u : std::size_t(gen() % (ea+1u));
            big_c[r] += ec;  off_c[r] = ec == 0u ? 0u : std::size_t(gen() % (ec+1u));
        }
        auto const wa = detail::generate_strides(big_a, pia);
        auto const wc = detail::generate_strides(big_c, pia);
        auto start_a = std::size_t{0}, start_c = std::size_t{0};
        for(unsigned r = 0u; r < rank; ++r){
            start_a += off_a[r]*wa[r];
            start_c += off_c[r]*wc[r];
        }
        ASSERT_TRUE(detail::is_valid_subtensor_strides(pia.data(), na.data(), wa.data(), rank));

        auto const a = gt::random_values<value_type>(gt::product(big_a), 21u);
        for(auto const& pib : {gt::indices_t{2u,1u}, gt::indices_t{1u,2u}}){
            auto const b = gt::random_values<value_type>(gt::product(nb), 22u);
            auto want = std::vector<value_type>(gt::product(big_c), value_type(-7));
            auto got  = want;
            gt::ttm_naive<value_type>(q, na, wa, a.data()+start_a, nb, pib, b, nc, wc, want.data()+start_c);
            // a trial without extra elements in any mode gives dense tensors, which the dense tests cover
            auto const dense = detail::is_dense_strides(pia.data(), na.data(), wa.data(), rank) && detail::is_dense_strides(pia.data(), nc.data(), wc.data(), rank);
            if constexpr (std::is_same_v<execution_policy, parallel_policy::batched_gemm_t>){
                if(!dense)
                    EXPECT_THROW((call_ttm<value_type, execution_policy, slicing_policy, fusion_policy>(q, rank, a.data()+start_a, na, wa, pia, b, nb, pib, got.data()+start_c, nc, wc)), std::runtime_error)
                        << "a subtensor with gaps must be refused by batched_gemm";
                continue;
            }
            call_ttm<value_type, execution_policy, slicing_policy, fusion_policy>(q, rank, a.data()+start_a, na, wa, pia, b, nb, pib, got.data()+start_c, nc, wc);
            auto message = std::string{};
            EXPECT_TRUE(gt::close_to(got, want, message)) << message << ", q=" << q << ", B " << (pib[0]==1u ? "column" : "row") << "-major";
        }
    }
}


// runs every valid number of fused modes with every configuration through plan and execute and checks C against the reference,
// for dense tensors and for cut subtensors
template<class value_type, unsigned rank>
inline void check_fused_modes(const std::size_t init, const std::size_t steps, bool cut)
{
    auto const shapes  = gt::generate_shapes      <std::size_t,rank> (std::vector<std::size_t>(rank,init),std::vector<std::size_t>(rank,steps));
    auto const layouts = gt::generate_permutations<std::size_t,rank> ();
    auto const cores   = detail::cores;

    auto configs = std::vector<detail::config>{
        {1u, 1u, detail::schedule::sequential},
        {1u, cores, detail::schedule::sequential},
        {cores, 1u, detail::schedule::loop},
        {cores, 1u, detail::schedule::loop, false},
        {cores, 1u, detail::schedule::taskloop},
        {cores, 1u, detail::schedule::task}};
    if(cores >= 2u){
        configs.push_back({cores/2u, 2u, detail::schedule::loop});
        // fewer threads than cores on the first cores
        configs.push_back({1u, cores/2u, detail::schedule::sequential, true, detail::placement::compact});
        configs.push_back({cores/2u, 1u, detail::schedule::loop, true, detail::placement::compact});
        configs.push_back({1u, 1u, detail::schedule::sequential, true, detail::placement::compact});
    }
    if(cores >= 4u)
        configs.push_back({cores/4u, 2u, detail::schedule::loop, true, detail::placement::compact});

    for(auto const& na : shapes){
        for(auto const& pia : layouts){
            // the cut variant sits in tensors with one more element in every mode, its offset is 0 to keep the code short
            auto big_a = na;
            if(cut) for(auto& n : big_a) n += 1u;
            auto const wa = detail::generate_strides(cut ? big_a : na, pia);
            auto const a = gt::random_values<value_type>(gt::product(cut ? big_a : na), 31u);
            for(unsigned q = 1u; q <= rank; ++q){
                auto const nb = gt::indices_t{na[q-1]*2u, na[q-1]};
                auto nc = na;
                nc[q-1] = nb[0];
                auto big_c = nc;
                if(cut) for(auto& n : big_c) n += 1u;
                auto const wc = detail::generate_strides(cut ? big_c : nc, pia);
                auto const qh = detail::inverse_mode(pia.begin(), pia.end(), q);
                auto const max_fused = qh > 1u ? qh-1 : 1u;

                for(auto const& pib : {gt::indices_t{1u,2u}, gt::indices_t{2u,1u}})
                for(auto fused = 1u; fused <= max_fused; ++fused)
                for(auto const& cf : configs){
                    auto const b = gt::random_values<value_type>(gt::product(nb), 32u);
                    auto want = std::vector<value_type>(gt::product(cut ? big_c : nc), value_type(-7));
                    auto got  = want;
                    gt::ttm_naive<value_type>(q, na, wa, a.data(), nb, pib, b, nc, wc, want.data());
                    auto const pl = detail::plan(fused, q, rank, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());
                    detail::execute(pl, cf, a.data(), b.data(), got.data());
                    auto message = std::string{};
                    EXPECT_TRUE(gt::close_to(got, want, message)) << message
                        << ", q=" << q << " fused=" << fused << " loop=" << cf.loop_threads << " blas=" << cf.blas_threads << (cut ? " cut" : " dense");
                }
            }
        }
    }
}

TEST(TensorTimesMatrix, EveryNumberOfFusedModes)
{
    check_fused_modes<double,3u>(2u,3,false);
    check_fused_modes<double,4u>(2u,2,false);
    check_fused_modes<double,5u>(2u,1,false);
}

TEST(TensorTimesMatrix, EveryNumberOfFusedModesOfCutSubtensors)
{
    check_fused_modes<double,3u>(2u,3,true);
    check_fused_modes<double,4u>(2u,2,true);
    check_fused_modes<float,5u>(2u,1,true);
}

TEST(TensorTimesMatrix, FusedModesGiveCallsAndRows)
{
    // na = (4,3,5,2), q = 3, first-order layout: qh = 3, so 1 and 2 fused modes are valid
    auto const na  = std::vector<std::size_t>{4,3,5,2}, pia = std::vector<std::size_t>{1,2,3,4};
    auto const nb  = std::vector<std::size_t>{6,5}, pib = std::vector<std::size_t>{1,2};
    auto const nc  = std::vector<std::size_t>{4,3,6,2};
    auto const wa  = detail::generate_strides(na,pia), wc = detail::generate_strides(nc,pia);
    auto const slices    = detail::plan(1u, 3u, 4u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());
    auto const subtensor = detail::plan(2u, 3u, 4u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());
    auto const largest   = detail::plan(0u, 3u, 4u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());
    EXPECT_EQ(slices.calls(), 6u);
    EXPECT_EQ(slices.rows(), 4u);
    EXPECT_EQ(subtensor.calls(), 2u);
    EXPECT_EQ(subtensor.rows(), 12u);
    EXPECT_EQ(largest.calls(), subtensor.calls());
    EXPECT_THROW(detail::plan(3u, 3u, 4u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data()), std::runtime_error);
}

TEST(TensorTimesMatrix, SplitBeyondCoresThrows)
{
    auto const na  = std::vector<std::size_t>{4,3,5,2}, pia = std::vector<std::size_t>{1,2,3,4};
    auto const nb  = std::vector<std::size_t>{6,5}, pib = std::vector<std::size_t>{1,2};
    auto const nc  = std::vector<std::size_t>{4,3,6,2};
    auto const wa  = detail::generate_strides(na,pia), wc = detail::generate_strides(nc,pia);
    auto const a = std::vector<double>(120), b = std::vector<double>(30);
    auto c = std::vector<double>(144);
    auto const pl = detail::plan(1u, 3u, 4u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());
    EXPECT_THROW(detail::execute(pl, {detail::cores, 2u, detail::schedule::loop}, a.data(), b.data(), c.data()), std::runtime_error);
}



// splits the one gemm of cases 6 and 7 into chunks with every configuration and checks C against the reference
template<class value_type, unsigned rank>
inline void check_chunks(const std::size_t init, const std::size_t steps)
{
    auto const shapes  = gt::generate_shapes      <std::size_t,rank> (std::vector<std::size_t>(rank,init),std::vector<std::size_t>(rank,steps));
    auto const layouts = gt::generate_permutations<std::size_t,rank> ();
    auto const cores   = detail::cores;

    auto configs = std::vector<detail::config>{
        {1u, 1u, detail::schedule::sequential},
        {cores, 1u, detail::schedule::loop},
        {cores, 1u, detail::schedule::task}};
    if(cores >= 2u){
        configs.push_back({cores/2u, 2u, detail::schedule::loop});
        // fewer threads than cores on the first cores
        configs.push_back({1u, cores/2u, detail::schedule::sequential, true, detail::placement::compact});
        configs.push_back({cores/2u, 1u, detail::schedule::loop, true, detail::placement::compact});
        configs.push_back({1u, 1u, detail::schedule::sequential, true, detail::placement::compact});
    }
    if(cores >= 4u)
        configs.push_back({cores/4u, 2u, detail::schedule::loop, true, detail::placement::compact});

    for(auto const& na : shapes){
        auto const a = gt::random_values<value_type>(gt::product(na), 41u);
        for(auto const& pia : layouts){
            auto const wa = detail::generate_strides(na,pia);
            for(unsigned q = 1u; q <= rank; ++q){
                if(!detail::is_case<6>(rank,q,pia.data()) && !detail::is_case<7>(rank,q,pia.data()))
                    continue;
                auto const nb = gt::indices_t{na[q-1]*2u, na[q-1]};
                auto nc = na;
                nc[q-1] = nb[0];
                auto const wc = detail::generate_strides(nc,pia);
                auto const nn = unsigned(a.size() / na[q-1]);

                for(auto const& pib : {gt::indices_t{1u,2u}, gt::indices_t{2u,1u}})
                for(auto chunks : {1u, 2u, 3u, nn})
                for(auto const& cf : configs){
                    if(chunks > nn) continue;
                    auto const b = gt::random_values<value_type>(gt::product(nb), 42u);
                    auto want = std::vector<value_type>(gt::product(nc), value_type(-7));
                    auto got  = want;
                    gt::ttm_naive<value_type>(q, na, wa, a.data(), nb, pib, b, nc, wc, want.data());
                    auto const pl = detail::plan(detail::plan::slices, q, rank, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), chunks);
                    EXPECT_EQ(pl.calls(), chunks);
                    detail::execute(pl, cf, a.data(), b.data(), got.data());
                    auto message = std::string{};
                    EXPECT_TRUE(gt::close_to(got, want, message)) << message
                        << ", q=" << q << " chunks=" << chunks << " loop=" << cf.loop_threads << " blas=" << cf.blas_threads;
                }
            }
        }
    }
}

TEST(TensorTimesMatrix, ChunksOfCases6And7)
{
    check_chunks<double,3u>(2u,3);
    check_chunks<float,4u>(2u,2);
}

TEST(TensorTimesMatrix, InvalidChunksThrow)
{
    auto const na  = std::vector<std::size_t>{4,3,5,2}, pia = std::vector<std::size_t>{1,2,3,4};
    auto const nb  = std::vector<std::size_t>{6,4}, pib = std::vector<std::size_t>{1,2};
    auto const wa  = detail::generate_strides(na,pia);
    auto const plan = [&](unsigned q, std::vector<std::size_t> const& nc, unsigned chunks){
        auto const wc = detail::generate_strides(nc,pia);
        return detail::plan(1u, q, 4u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), chunks);
    };
    auto const nc1 = std::vector<std::size_t>{6,3,5,2};   // q = 1 = pi_1, case 6 with nn = 30
    EXPECT_NO_THROW(plan(1u, nc1, 30u));
    EXPECT_THROW(plan(1u, nc1, 31u), std::runtime_error);
    EXPECT_THROW(plan(1u, nc1, 0u), std::runtime_error);
    auto const nc3 = std::vector<std::size_t>{4,3,6,2};   // q = 3, case 8
    EXPECT_THROW(plan(3u, nc3, 2u), std::runtime_error);
}



// One typed suite for the public policies: dense tensors of the orders 1 to 4 in double and float,
// and subtensors that are contiguous but cut.
template<class parallel_t, class slicing_t, class fusion_t>
struct policies { using parallel = parallel_t; using slicing = slicing_t; using fusion = fusion_t; };

namespace pp = parallel_policy;
namespace sl = slicing_policy;
namespace fu = fusion_policy;

using policy_sets = ::testing::Types<
    policies<pp::sequential_t,         sl::slice_t,     fu::none_t>,
    policies<pp::sequential_t,         sl::subtensor_t, fu::none_t>,
    policies<pp::parallel_blas_t,      sl::slice_t,     fu::none_t>,
    policies<pp::parallel_blas_t,      sl::subtensor_t, fu::none_t>,
    policies<pp::parallel_taskloop_t,  sl::slice_t,     fu::none_t>,
    policies<pp::parallel_taskloop_t,  sl::subtensor_t, fu::none_t>,
    policies<pp::parallel_task_t,      sl::slice_t,     fu::none_t>,
    policies<pp::parallel_task_t,      sl::subtensor_t, fu::none_t>,
    policies<pp::parallel_loop_t,      sl::slice_t,     fu::outer_t>,
    policies<pp::parallel_loop_t,      sl::slice_t,     fu::all_t>,
    policies<pp::parallel_loop_t,      sl::subtensor_t, fu::all_t>,
    policies<pp::parallel_loop_blas_t, sl::slice_t,     fu::all_t>,
    policies<pp::parallel_loop_blas_t, sl::subtensor_t, fu::all_t>,
    policies<pp::combined_t,           sl::combined_t,  fu::all_t>,
    policies<pp::batched_gemm_t,       sl::subtensor_t, fu::all_t>
>;

template<class set>
class TensorTimesMatrixPolicies : public ::testing::Test {};
TYPED_TEST_SUITE(TensorTimesMatrixPolicies, policy_sets);

template<class set, class value_type>
inline void check_policy_set()
{
    using ep = typename set::parallel;
    using sp = typename set::slicing;
    using fp = typename set::fusion;
    check_tensor_times_matrix<value_type,ep,sp,fp,1u>(2u,3);
    check_tensor_times_matrix<value_type,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<value_type,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<value_type,ep,sp,fp,4u>(2u,3);
}

TYPED_TEST(TensorTimesMatrixPolicies, DenseDouble)
{
#if !defined USE_MKL
    if constexpr (std::is_same_v<typename TypeParam::parallel, pp::batched_gemm_t>)
        GTEST_SKIP() << "batched_gemm of case 8 needs MKL";
#endif
    check_policy_set<TypeParam,double>();
}

TYPED_TEST(TensorTimesMatrixPolicies, DenseFloat)
{
#if !defined USE_MKL
    if constexpr (std::is_same_v<typename TypeParam::parallel, pp::batched_gemm_t>)
        GTEST_SKIP() << "batched_gemm of case 8 needs MKL";
#endif
    check_policy_set<TypeParam,float>();
}

TYPED_TEST(TensorTimesMatrixPolicies, CutSubtensors)
{
    using ep = typename TypeParam::parallel;
    using sp = typename TypeParam::slicing;
    using fp = typename TypeParam::fusion;
    check_cut_subtensors<double,ep,sp,fp,1u>(2u,2);
    check_cut_subtensors<double,ep,sp,fp,2u>(2u,3);
    check_cut_subtensors<double,ep,sp,fp,3u>(2u,2);
    check_cut_subtensors<float ,ep,sp,fp,4u>(2u,2);
}


TYPED_TEST(TensorTimesMatrixPolicies, ThreadSplitsOfLoopBlas)
{
    if constexpr (std::is_same_v<typename TypeParam::parallel, pp::parallel_loop_blas_t>){
        using sp = typename TypeParam::slicing;
        using fp = typename TypeParam::fusion;
        // small shapes keep the test cheap; 0 picks the split automatically, 2*cores is clamped
        for(auto loop_threads : {0u, 1u, 2u, 2u*detail::cores}){
            check_tensor_times_matrix<double,pp::parallel_loop_blas_t,sp,fp,3u>(2u,2, loop_threads);
            check_tensor_times_matrix<float ,pp::parallel_loop_blas_t,sp,fp,4u>(2u,2, loop_threads);
        }
    }
}

// Case 8 without MKL fails instead of leaving C as it was
#ifndef USE_MKL
TEST(TensorTimesMatrix, BatchedGemmOfCase8NeedsMkl)
{
    auto const na = gt::indices_t{2u,3u,4u}, pia = gt::indices_t{1u,2u,3u}, nb = gt::indices_t{5u,3u}, pib = gt::indices_t{1u,2u}, nc = gt::indices_t{2u,5u,4u};
    auto const wa = detail::generate_strides(na,pia), wc = detail::generate_strides(nc,pia);
    auto const a = gt::random_values<double>(24u, 1u), b = gt::random_values<double>(15u, 2u);
    auto c = std::vector<double>(40u);
    EXPECT_THROW(ttm(parallel_policy::batched_gemm, slicing_policy::subtensor, fusion_policy::all, 2u, 3u,
                     a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), pib.data(), c.data(), nc.data(), wc.data()), std::runtime_error);
}
#endif

// Every stride layout that is not contiguous-but-cut is refused with an exception, none computes a wrong C
TEST(TensorTimesMatrix, InvalidStridesThrow)
{
    using indices = gt::indices_t;
    auto const na = indices{4u,3u,5u}, pia = indices{1u,2u,3u}, nb = indices{6u,3u}, pib = indices{1u,2u}, nc = indices{4u,6u,5u};
    auto const wa = detail::generate_strides(na,pia), wc = detail::generate_strides(nc,pia);
    auto const a = std::vector<double>(4u*3u*5u*4u, 1.0), b = std::vector<double>(18u, 1.0);
    auto c = std::vector<double>(4u*6u*5u*4u);
    auto const run = [&](indices const& w1, indices const& w2, indices const& n1, indices const& n2, indices const& p1, indices const& pb, double const* pa, double const* pbm, double* pc){
        ttm(parallel_policy::sequential, slicing_policy::slice, fusion_policy::none, 2u, 3u,
            pa, n1.data(), w1.data(), p1.data(), pbm, nb.data(), pb.data(), pc, n2.data(), w2.data());
    };
    EXPECT_NO_THROW(run(wa, wc, na, nc, pia, pib, a.data(), b.data(), c.data()));

    // a step in the innermost mode
    EXPECT_THROW(run(indices{2u,4u,12u}, wc, na, nc, pia, pib, a.data(), b.data(), c.data()), std::runtime_error);
    // a stride that overlaps the previous mode
    EXPECT_THROW(run(indices{1u,3u,12u}, wc, na, nc, pia, pib, a.data(), b.data(), c.data()), std::runtime_error);
    // a negative stride wraps to a huge unsigned value
    EXPECT_THROW(run(indices{1u,std::size_t(-4),12u}, wc, na, nc, pia, pib, a.data(), b.data(), c.data()), std::runtime_error);
    // the same for C
    EXPECT_THROW(run(wa, indices{2u,8u,48u}, na, nc, pia, pib, a.data(), b.data(), c.data()), std::runtime_error);
    // pib is null, a pointer is null, nc differs from na in a mode that is not q
    EXPECT_THROW(ttm(parallel_policy::sequential, slicing_policy::slice, fusion_policy::none, 2u, 3u,
                     a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), static_cast<std::size_t const*>(nullptr), c.data(), nc.data(), wc.data()), std::runtime_error);
    EXPECT_THROW(run(wa, wc, na, indices{4u,6u,4u}, pia, pib, a.data(), b.data(), c.data()), std::runtime_error);
    EXPECT_THROW(run(wa, wc, na, nc, pia, pib, a.data(), nullptr, c.data()), std::runtime_error);
}

// The case checks of the plan
TEST(TensorTimesMatrix, PlanOfCutSubtensorsLoopsOverTheGaps)
{
    // A cut out of (6,5,7) with extents (4,3,5): the first mode has a gap to the second, so no mode fuses
    using indices = gt::indices_t;
    auto const na = indices{4u,3u,5u}, pia = indices{1u,2u,3u}, nb = indices{2u,3u}, pib = indices{1u,2u}, nc = indices{4u,2u,5u};
    auto const wa = detail::generate_strides(indices{6u,5u,7u}, pia), wc = detail::generate_strides(indices{6u,5u,7u}, pia);
    auto const pl = detail::plan(0u, 2u, 3u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());
    EXPECT_EQ(pl.rows(), 4u);
    EXPECT_EQ(pl.calls(), 5u);     // the loop over mode 3, mode 1 is the only row mode
    EXPECT_FALSE(pl.single());
    EXPECT_THROW(detail::plan(0u, 2u, 3u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), 2u), std::runtime_error);
}

// A BLAS dimension above the int range is refused instead of wrapping around
TEST(TensorTimesMatrix, DimensionsAboveIntThrow)
{
    using indices = gt::indices_t;
    auto const huge = std::size_t(1) << 31;
    auto const na = indices{huge,3u}, pia = indices{1u,2u}, nb = indices{2u,3u}, pib = indices{1u,2u}, nc = indices{huge,2u};
    auto const wa = indices{1u,huge}, wc = indices{1u,huge};
    EXPECT_THROW(detail::plan(0u, 2u, 2u, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data()), std::runtime_error);
}

// The speed test compares the median time of ttm with the median time of one plain gemm of the same m, n and k.
// It runs only where TTM_SPEED_TEST is set, a loaded or small machine would make the ratio meaningless.
// TTM_SPEED_RATIO (default 1.3) is the largest accepted ratio of the two medians.
TEST(TensorTimesMatrix, SpeedAgainstOneGemm)
{
    if(!std::getenv("TTM_SPEED_TEST"))
        GTEST_SKIP() << "set TTM_SPEED_TEST=1 on a quiet machine to run the speed test";
    auto const ratio_limit = std::getenv("TTM_SPEED_RATIO") ? std::atof(std::getenv("TTM_SPEED_RATIO")) : 1.3;

    // first-order layout and q = 1 is case 6, one gemm C(m,nn) = B(m,nq) A(nq,nn) with nn = n2*n3
    auto const nq = std::size_t(256), n2 = std::size_t(256), n3 = std::size_t(64), m = std::size_t(256);
    auto const na = gt::indices_t{nq,n2,n3}, pia = gt::indices_t{1u,2u,3u}, nb = gt::indices_t{m,nq}, pib = gt::indices_t{1u,2u}, nc = gt::indices_t{m,n2,n3};
    auto const wa = detail::generate_strides(na,pia), wc = detail::generate_strides(nc,pia);
    auto const a = gt::random_values<double>(gt::product(na), 1u), b = gt::random_values<double>(gt::product(nb), 2u);
    auto c = std::vector<double>(gt::product(nc));

    using clock = std::chrono::steady_clock;
    auto const median = [](auto&& call){
        for(int i = 0; i < 3; ++i) call();   // warm up
        auto t = std::vector<double>(11u);
        for(auto& x : t){
            auto const t0 = clock::now();
            call();
            x = std::chrono::duration<double>(clock::now() - t0).count();
        }
        std::sort(t.begin(), t.end());
        return t[t.size()/2];
    };

    auto const t_gemm = median([&]{
        detail::set_blas_threads_max();
        detail::gemm_col::run<double>(b.data(), a.data(), c.data(), m, n2*n3, nq, m, nq, m);
    });
    auto const t_ttm = median([&]{
        ttm(parallel_policy::parallel_blas, slicing_policy::subtensor, fusion_policy::none, 1u, 3u,
            a.data(), na.data(), wa.data(), pia.data(), b.data(), nb.data(), pib.data(), c.data(), nc.data(), wc.data());
    });
    EXPECT_LE(t_ttm/t_gemm, ratio_limit) << "median ttm " << t_ttm << " s, median gemm " << t_gemm << " s";
}

TEST(SplitThreads, ProductNeverExceedsCores)
{
    using detail::cores;
    for(auto loop_threads : {0u, 1u, 2u, 3u, cores/2u, cores, 2u*cores})
        for(auto iterations : {std::size_t{1}, std::size_t{2}, std::size_t{cores}, std::size_t{1000}}){
            auto const split = detail::split_threads(loop_threads, iterations);
            EXPECT_GE(split.loop_threads, 1u);
            EXPECT_GE(split.blas_threads, 1u);
            EXPECT_LE(split.loop_threads*split.blas_threads, cores);
            if(loop_threads == 0u){
                EXPECT_EQ(split.loop_threads, std::min<std::size_t>(iterations, cores));
            }
        }
}


#ifdef USE_MKL
TEST(SplitThreads, InnerBlasThreadsRestoreMklValue)
{
    mkl_set_num_threads_local(3);
    {
        auto const inner = detail::inner_blas_threads{1u};
        EXPECT_EQ(mkl_get_max_threads(), 1);
    }
    EXPECT_EQ(mkl_get_max_threads(), 3);
    mkl_set_num_threads_local(0);
}
#endif


#if defined USE_MKL || defined USE_BLIS
// MKL and BLIS keep the BLAS threads per thread, the OpenMP pool threads must get their previous value back
TEST(SplitThreads, InnerBlasThreadsDoNotLeakIntoLoopThreads)
{
    auto const nested = detail::nested_parallelism{};
    int before[2] = {}, after[2] = {};
    #pragma omp parallel num_threads(2)
    before[omp_get_thread_num()] = detail::get_blas_threads();
    #pragma omp parallel num_threads(2)
    {
        auto const inner = detail::inner_blas_threads{unsigned(before[omp_get_thread_num()]) + 1u};
    }
    #pragma omp parallel num_threads(2)
    after[omp_get_thread_num()] = detail::get_blas_threads();
    EXPECT_EQ(after[0], before[0]);
    EXPECT_EQ(after[1], before[1]);
}
#endif

#ifdef _OPENMP
// A BLAS call may open one team below the active level and that team none; otherwise the sgemv of AOCL-BLAS 4.2 opens
// teams of its own inside the team of its sgemm. libgomp reads a large limit back as 255, so the tests compare with the
// value read back.
TEST(BlasLevels, OneTeamBelowTheActiveLevel)
{
    auto const saved = omp_get_max_active_levels();
    omp_set_max_active_levels(8);
    auto const set = omp_get_max_active_levels();
    auto inner = 0, nested = 0;
    {
        auto const levels = detail::blas_levels{};
        EXPECT_EQ(omp_get_max_active_levels(), omp_get_active_level() + 1);
        #pragma omp parallel num_threads(2)
        if(omp_get_thread_num() == 0){
            inner = omp_get_num_threads();
            #pragma omp parallel num_threads(2)
            if(omp_get_thread_num() == 0)
                nested = omp_get_num_threads();
        }
    }
    EXPECT_EQ(inner, 2);
    EXPECT_EQ(nested, 1);
    EXPECT_EQ(omp_get_max_active_levels(), set);
    omp_set_max_active_levels(saved);
}

// Inside a parallel region of the caller the limit counts from the active level of each thread
TEST(BlasLevels, CountFromTheActiveLevel)
{
    auto const saved = omp_get_max_active_levels();
    omp_set_max_active_levels(8);
    auto const set = omp_get_max_active_levels();
    int inner[2] = {}, nested[2] = {}, restored[2] = {};
    #pragma omp parallel num_threads(2)
    {
        auto const t = omp_get_thread_num();
        {
            auto const levels = detail::blas_levels{};
            #pragma omp parallel num_threads(2)
            if(omp_get_thread_num() == 0){
                inner[t] = omp_get_num_threads();
                #pragma omp parallel num_threads(2)
                if(omp_get_thread_num() == 0)
                    nested[t] = omp_get_num_threads();
            }
        }
        restored[t] = omp_get_max_active_levels();
    }
    for(auto t : {0, 1}){
        EXPECT_EQ(inner[t], 2);
        EXPECT_EQ(nested[t], 1);
        EXPECT_EQ(restored[t], set);
    }
    omp_set_max_active_levels(saved);
}

// ttm raises the limit to the levels it needs, counted from the active level, and never lowers a higher limit of the caller
TEST(BlasLevels, NestedParallelismNeverLowersTheLimit)
{
    auto const saved = omp_get_max_active_levels();
    omp_set_max_active_levels(5);
    {
        auto const nested = detail::nested_parallelism{2};
        EXPECT_EQ(omp_get_max_active_levels(), 5);
    }
    EXPECT_EQ(omp_get_max_active_levels(), 5);
    omp_set_max_active_levels(1);
    {
        auto const nested = detail::nested_parallelism{3};
        EXPECT_EQ(omp_get_max_active_levels(), 3);
    }
    EXPECT_EQ(omp_get_max_active_levels(), 1);
    // inside a team of the caller each thread counts from its active level and gets its own value back
    omp_set_max_active_levels(2);
    int inside[2] = {}, restored[2] = {};
    #pragma omp parallel num_threads(2)
    {
        auto const t = omp_get_thread_num();
        {
            auto const nested = detail::nested_parallelism{2};
            inside[t] = omp_get_max_active_levels();
        }
        restored[t] = omp_get_max_active_levels();
    }
    for(auto t : {0, 1}){
        EXPECT_EQ(inside[t], 3);   // active level 1 plus 2
        EXPECT_EQ(restored[t], 2);
    }
    omp_set_max_active_levels(saved);
}

// The BLAS wrappers leave the limit of the caller as they found it
TEST(BlasLevels, WrappersRestoreTheLimit)
{
    auto const saved = omp_get_max_active_levels();
    omp_set_max_active_levels(8);
    auto const set = omp_get_max_active_levels();
    auto a = std::vector<double>(4, 1.0), b = std::vector<double>(4, 1.0), c = std::vector<double>(4, 0.0);
    detail::gemm_col::run(a.data(), b.data(), c.data(), 2u, 2u, 2u, 2u, 2u, 2u);
    EXPECT_EQ(c[0], 2.0);
    EXPECT_EQ(omp_get_max_active_levels(), set);
    detail::gemv_col::run(a.data(), b.data(), c.data(), 2u, 2u, 2u);
    EXPECT_EQ(c[0], 2.0);
    EXPECT_EQ(omp_get_max_active_levels(), set);
    omp_set_max_active_levels(saved);
}
#endif

#ifdef __linux__
// With OMP_PROC_BIND the mask of the main thread shows one place only, the cores must still cover all places
TEST(SplitThreads, CoresWithinProcessCpus)
{
    auto cpus = std::set<int>{};
    for(int p = 0; p < omp_get_num_places(); ++p){
        auto ids = std::vector<int>(std::size_t(omp_get_place_num_procs(p)));
        omp_get_place_proc_ids(p, ids.data());
        cpus.insert(ids.begin(), ids.end());
    }
    auto mask = cpu_set_t{};
    CPU_ZERO(&mask);
    ASSERT_EQ(sched_getaffinity(0, sizeof(mask), &mask), 0);
    auto const limit = cpus.empty() ? unsigned(CPU_COUNT(&mask)) : unsigned(cpus.size());
    auto const cores = detail::cores;
    EXPECT_GE(cores, 1u);
    EXPECT_LE(cores, limit);
    if(auto const places = std::getenv("OMP_PLACES"); places && std::string(places) == "cores"){
        EXPECT_EQ(cores, unsigned(omp_get_num_places()));
    }
}
#endif
