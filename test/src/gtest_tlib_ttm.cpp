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

#include <set>
#include <string>
#include <vector>
#include <numeric>

using namespace tlib::ttm;

template<class value_type, class size_type>
inline void 
ttm_init_recursive(
        const size_type r,
        const size_type q1,
        size_type j,
        size_type& k,
        std::vector<value_type> & a,
        std::vector<size_type> const& na,
        std::vector<size_type> const& wa,
        std::vector<size_type> const& pia)
{
    if(r==q1)
        ttm_init_recursive(r-1,q1,j,k, a, na, wa, pia);
    else if(r>0 && r!=q1)
        for(auto i = 0ul; i < na[pia[r-1]-1]; ++i, j+=wa[pia[r-1]-1])
            ttm_init_recursive(r-1,q1,j,k, a, na, wa, pia);
    else
        for(auto i = 0ul; i < na[pia[q1-1]-1]; ++i, j+=wa[pia[q1-1]-1])
            a[j] = ++k;
}

template<class value_type, class size_type>
inline void ttm_init(
        size_type const q,
        std::vector<value_type> & a,
        std::vector<size_type> const& na,
        std::vector<size_type> const& wa,
        std::vector<size_type> const& pia)
{
    assert(na.size() == wa .size());
    assert(wa.size() == pia.size());

    const size_type p  = na.size();
    assert(p>=2);
    assert(1<=q && q <= p);

    const size_type qh = detail::inverse_mode(pia.begin(), pia.end(), q );
    assert(1<=qh && qh <= p);

    size_type k = 0ul;

    ttm_init_recursive(p,qh,0ul,k,a,na,wa,pia);
}



/* \brief creates a reference value
 *
 *
 * \param a input cube
 * \param j relative memory index except iq*wq
 * \param q contraction mode
*/
template<class value_type>
inline value_type refc(std::vector<value_type> const& a, std::size_t j, std::size_t jq) // unsigned q
{
    static auto sum = [](auto n) { return (n*(n+1))/2u; };
    // j = i(1)*w(1) + ... + i(q-1)*w(q-1) + i(q+1)*w(q+1) + ... + i(p)*w(p)
    return sum(a[jq]) - sum(a[j]-1.0);
}


template<class value_type, class size_type>
inline bool
ttm_check(
        const unsigned r,    // 1<=r<=p, initially p
        const unsigned q,    // 1<=q<=p
        const unsigned qhat, // 1<=qh<=p
        std::size_t ja,      // initially 0
        std::size_t jc,      // initially 0
        std::vector<value_type> const& a,
        std::vector<size_type> const& na,
        std::vector<size_type> const& wa,
        std::vector<size_type> const& pia,
        std::vector<value_type> const& c,
        std::vector<size_type> const& nc,
        std::vector<size_type> const& wc,
        std::vector<size_type> const& pic)
{


    if(r>0){
        if(r == qhat){
            return ttm_check(r-1,q,qhat, ja,jc, a,na,wa,pia, c,nc,wc, pic);
        }
        else{
            auto piar = pia[r-1]-1;
            auto picr = pic[r-1]-1;
            for(auto i = 0ul; i < nc[picr]; ++i, ja+=wa[piar], jc+=wc[picr])
                if(!ttm_check(r-1,q,qhat, ja,jc, a,na,wa,pia, c,nc,wc,pic))
                    return false;
            return true;
        }
    }
    else{
        auto q1 = q-1;
        auto jq = ja + (na[q1]-1)*wa[q1];
        auto ref = refc(a,ja,jq);
        for(auto i = 0ul; i < nc[q1]; ++i, jc+=wc[q1]){
            testing::internal::FloatingPoint<value_type> lhs(c[jc]), rhs(ref);
            if (!lhs.AlmostEquals(rhs)) {
              return false;
            }
        }
        return true;
    }
}


// extra arguments are passed to detail::ttm after the order p, e.g. the number of loop threads
template<class value_type, class size_type, class execution_policy, class slicing_policy, class fusion_policy, unsigned rank, class ... extra_t>
inline void check_tensor_times_matrix(const size_type init, const size_type steps, extra_t ... extra)
{

    auto init_v  = std::vector<size_type>(rank,init );
    auto steps_v = std::vector<size_type>(rank,steps);

    auto shapes  = tlib::gtest::generate_shapes      <size_type,rank> (init_v,steps_v);
    auto layouts = tlib::gtest::generate_permutations<size_type,rank> ();

    auto ep = execution_policy();
    auto sp = slicing_policy();
    auto fp = fusion_policy();

    auto cm = std::vector{1ul,2ul};
    auto rm = std::vector{2ul,1ul};



    for(auto const& na : shapes)
    {

        assert(detail::is_valid_shape(na.begin(), na.end()));

        auto nna = std::accumulate(na.begin(),na.end(), 1ul, std::multiplies<size_type>());
        auto a   = std::vector<value_type>(nna,value_type{});

//        auto na0 = na[0];
//        if(std::all_of(na.begin(),na.end(),[na0](auto n){ return n == na0; } ))
//            continue;

        for(auto const& pia : layouts)
        {
            assert(detail::is_valid_layout(pia.begin(), pia.end()));

            auto wa = detail::generate_strides (na ,pia );

            assert(detail::is_valid_strides(pia.begin(), pia.end(),wa.begin()));

//           std::cout <<"pia = [ "; std::copy(pia.begin(), pia.end(), std::ostream_iterator<value_type>(std::cout, " ")); std::cout <<"];" << std::endl;

            for(auto q = 1ul; q <= rank; ++q)
            {
//                 if(q != 2u)
//                    continue;

                ttm_init(q,a,na,wa,pia);

                auto naq = na[q-1];

                auto nb = std::vector{naq*2,naq}; // mxnq
                auto b = std::vector(nb[0]*nb[1],value_type{1});


                const size_type p  = na.size();

                assert(1u < p);
                assert(1u <= q && q <= p);

                auto const nq = na.at(q-1);
                auto const m  = nb.at(0);
                assert(nb.at(1) == nq);


                auto pic = pia; // detail::generate_output_layout(pia,q);
                auto nc  = na; // detail::generate_output_shape (na ,q);
                nc.at(q-1) = m;
                auto wa  = detail::generate_strides(na,pia);
                auto wc  = detail::generate_strides(nc,pic);
                auto nnc = std::accumulate(nc.begin(),nc.end(), 1ul, std::multiplies<size_type>());
                auto c = std::vector(nnc,value_type{});



                auto qh = detail::inverse_mode(pia.begin(), pia.end(), q);


                {
                    if constexpr (sizeof...(extra) == 0)
                        ttm(ep,sp,fp,
                            q,p,
                            a.data(), na.data(), wa.data(), pia.data(),
                            b.data(), nb.data(), rm.data(),
                            c.data(), nc.data(), wc.data());
                    else
                        detail::ttm(ep,sp,fp,
                            unsigned(q),unsigned(p), extra...,
                            a.data(), na.data(), wa.data(), pia.data(),
                            b.data(), nb.data(), rm.data(),
                            c.data(), nc.data(), wc.data());
                        
                    bool test = ttm_check(p,q,qh, 0u,0u,
                                          a, na, wa, pia,
                                          c, nc, wc, pic);
                    EXPECT_TRUE(test);
                }


                {
                    if constexpr (sizeof...(extra) == 0)
                        ttm(ep,sp,fp,
                            q,p,
                            a.data(), na.data(), wa.data(), pia.data(),
                            b.data(), nb.data(), cm.data(),
                            c.data(), nc.data(), wc.data());
                    else
                        detail::ttm(ep,sp,fp,
                            unsigned(q),unsigned(p), extra...,
                            a.data(), na.data(), wa.data(), pia.data(),
                            b.data(), nb.data(), cm.data(),
                            c.data(), nc.data(), wc.data());
                        
                    bool test = ttm_check(p,q,qh, 0u,0u,
                                          a, na, wa, pia,
                                          c, nc, wc, pic);
                    EXPECT_TRUE(test);
                }

//                auto A = tlib::gtest::tensor(na,a,pia);
//                auto B = tlib::gtest::matrix(nb,b,rm);
//                auto C = tlib::gtest::tensor(nc,c,pic);

//                std::cout << "q=" << q << ", qh=" << qh << std::endl;
//                std::cout << "na = [ "; std::copy(na.begin(), na.end(), std::ostream_iterator<value_type>(std::cout, " ")); std::cout <<"];" << std::endl;
//                std::cout << "nc = [ "; std::copy(nc.begin(), nc.end(), std::ostream_iterator<value_type>(std::cout, " ")); std::cout <<"];" << std::endl;
//                std::cout << "wa = [ "; std::copy(wa.begin(), wa.end(), std::ostream_iterator<value_type>(std::cout, " ")); std::cout <<"];" << std::endl;
//                std::cout << "wc = [ "; std::copy(wc.begin(), wc.end(), std::ostream_iterator<value_type>(std::cout, " ")); std::cout <<"];" << std::endl;
//                std::cout << "A = " << A << std::endl;
//                std::cout << "B = " << B << std::endl;
//                std::cout << "C = " << C << std::endl;

            } // 1<=q<=p
            // break;
        } // layouts
         // break;
    } // shapes
}


// runs every valid number of fused modes with every configuration through plan and execute and checks C against the reference
template<class value_type, class size_type, unsigned rank>
inline void check_fused_modes(const size_type init, const size_type steps)
{
    auto const shapes  = tlib::gtest::generate_shapes      <size_type,rank> (std::vector<size_type>(rank,init),std::vector<size_type>(rank,steps));
    auto const layouts = tlib::gtest::generate_permutations<size_type,rank> ();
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
        auto a = std::vector<value_type>(std::accumulate(na.begin(),na.end(), 1ul, std::multiplies<size_type>()));
        for(auto const& pia : layouts){
            auto const wa = detail::generate_strides(na,pia);
            for(auto q = 1ul; q <= rank; ++q){
                ttm_init(q,a,na,wa,pia);
                auto const nb = std::vector{na[q-1]*2,na[q-1]};
                auto const b  = std::vector(nb[0]*nb[1],value_type{1});
                auto nc = na;
                nc[q-1] = nb[0];
                auto const wc = detail::generate_strides(nc,pia);
                auto const qh = detail::inverse_mode(pia.begin(), pia.end(), q);
                auto const max_fused = detail::is_case<8>(rank,q,pia.data()) ? qh-1 : 1u;

                for(auto const& pib : {std::vector{1ul,2ul}, std::vector{2ul,1ul}})
                for(auto fused = 1u; fused <= max_fused; ++fused)
                for(auto const& cf : configs){
                    auto c = std::vector<value_type>(std::accumulate(nc.begin(),nc.end(), 1ul, std::multiplies<size_type>()));
                    auto const pl = detail::plan(fused, unsigned(q), rank, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data());
                    detail::execute(pl, cf, a.data(), b.data(), c.data());
                    EXPECT_TRUE(ttm_check(rank,q,qh, 0u,0u, a, na, wa, pia, c, nc, wc, pia))
                        << "q=" << q << " fused=" << fused << " loop=" << cf.loop_threads << " blas=" << cf.blas_threads;
                }
            }
        }
    }
}

TEST(TensorTimesMatrix, EveryNumberOfFusedModes)
{
    check_fused_modes<double,std::size_t,3u>(2u,3);
    check_fused_modes<double,std::size_t,4u>(2u,2);
    check_fused_modes<double,std::size_t,5u>(2u,1);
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
template<class value_type, class size_type, unsigned rank>
inline void check_chunks(const size_type init, const size_type steps)
{
    auto const shapes  = tlib::gtest::generate_shapes      <size_type,rank> (std::vector<size_type>(rank,init),std::vector<size_type>(rank,steps));
    auto const layouts = tlib::gtest::generate_permutations<size_type,rank> ();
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
        auto a = std::vector<value_type>(std::accumulate(na.begin(),na.end(), 1ul, std::multiplies<size_type>()));
        for(auto const& pia : layouts){
            auto const wa = detail::generate_strides(na,pia);
            for(auto q = 1ul; q <= rank; ++q){
                if(!detail::is_case<6>(rank,q,pia.data()) && !detail::is_case<7>(rank,q,pia.data()))
                    continue;
                ttm_init(q,a,na,wa,pia);
                auto const nb = std::vector{na[q-1]*2,na[q-1]};
                auto const b  = std::vector(nb[0]*nb[1],value_type{1});
                auto nc = na;
                nc[q-1] = nb[0];
                auto const wc = detail::generate_strides(nc,pia);
                auto const qh = detail::inverse_mode(pia.begin(), pia.end(), q);
                auto const nn = unsigned(a.size() / na[q-1]);

                for(auto const& pib : {std::vector{1ul,2ul}, std::vector{2ul,1ul}})
                for(auto chunks : {1u, 2u, 3u, nn})
                for(auto const& cf : configs){
                    if(chunks > nn) continue;
                    auto c = std::vector<value_type>(std::accumulate(nc.begin(),nc.end(), 1ul, std::multiplies<size_type>()));
                    auto const pl = detail::plan(detail::plan::slices, unsigned(q), rank, na.data(), wa.data(), pia.data(), nb.data(), pib.data(), nc.data(), wc.data(), chunks);
                    EXPECT_EQ(pl.calls(), chunks);
                    detail::execute(pl, cf, a.data(), b.data(), c.data());
                    EXPECT_TRUE(ttm_check(rank,q,qh, 0u,0u, a, na, wa, pia, c, nc, wc, pia))
                        << "q=" << q << " chunks=" << chunks << " loop=" << cf.loop_threads << " blas=" << cf.blas_threads;
                }
            }
        }
    }
}

TEST(TensorTimesMatrix, ChunksOfCases6And7)
{
    check_chunks<double,std::size_t,3u>(2u,3);
    check_chunks<double,std::size_t,4u>(2u,2);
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


TEST(TensorTimesMatrix, SequentialSliceNoFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::sequential_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,slicing_policy,fp,5u>(2u,3);
}


TEST(TensorTimesMatrix, ParallelGemmSliceNoFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_blas_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
}

TEST(TensorTimesMatrix, ParallelTaskLoopSliceNoFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_taskloop_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
}

TEST(TensorTimesMatrix, ParallelTaskSliceNoFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_task_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
}



TEST(TensorTimesMatrix, ParallelGemmSubtensorNoFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_blas_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}

TEST(TensorTimesMatrix, ParallelLoopSliceOuterFusion)
{

    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_loop_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::outer_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}


TEST(TensorTimesMatrix, ParallelLoopSliceAllFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_loop_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::all_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}


TEST(TensorTimesMatrix, ParallelLoopParallelGemmSliceAllFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_loop_blas_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::all_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}




TEST(TensorTimesMatrix, SequentialSubtensorNoFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::sequential_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}


TEST(TensorTimesMatrix, ParallelTaskLoopSubtensorNone)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_taskloop_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}

TEST(TensorTimesMatrix, ParallelTaskSubtensorNone)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_task_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::none_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}

TEST(TensorTimesMatrix, ParallelLoopSubtensorOuterFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_loop_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::all_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}

TEST(TensorTimesMatrix, ParallelLoopParallelGemmSubtensorOuterFusion)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_loop_blas_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::all_t;

    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);
}


#ifdef USE_MKLBLAS
TEST(TensorTimesMatrix, BatchedGemmSubtensorOuterFusion)
{

    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::batched_gemm_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::all_t;


    check_tensor_times_matrix<vt,st,ep,sp,fp,2u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,3);
    check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,3);
//    check_tensor_times_matrix<vt,st,ep,sp,fp,5u>(2u,3);

}
#endif


TEST(TensorTimesMatrix, ParallelLoopParallelGemmSliceAllFusionThreadSplits)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_loop_blas_t;
    using sp = slicing_policy::slice_t;
    using fp = fusion_policy::all_t;

    // small shapes keep the test cheap; 0 picks the split automatically, 2*cores is clamped
    for(auto loop_threads : {0u, 1u, 2u, 2u*detail::cores}){
        check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,2, loop_threads);
        check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,2, loop_threads);
    }
}


TEST(TensorTimesMatrix, ParallelLoopParallelGemmSubtensorAllFusionThreadSplits)
{
    using vt = double;
    using st = std::size_t;
    using ep = parallel_policy::parallel_loop_blas_t;
    using sp = slicing_policy::subtensor_t;
    using fp = fusion_policy::all_t;

    for(auto loop_threads : {0u, 1u, 2u, 2u*detail::cores}){
        check_tensor_times_matrix<vt,st,ep,sp,fp,3u>(2u,2, loop_threads);
        check_tensor_times_matrix<vt,st,ep,sp,fp,4u>(2u,2, loop_threads);
    }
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
