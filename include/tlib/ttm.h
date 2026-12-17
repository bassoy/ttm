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

#include "detail/ttm.h"
#include "detail/tensor.h"
#include "detail/tags.h"

namespace tlib::ttm
{
		

/**
 * \brief Implements a mode-q tensor-times-matrix multiplication
 *
 *  C( [k1, j, k2] ) =  sum_iq A ( [k1,iq,k2] ) * B (j,iq) with k1=(i{1},...,i{q-1}), k2=(i{q+1},...,i{p})
 *
 * A and C are tensors or subtensors that are contiguous but cut: the first mode of the layout has stride 1 and the
 * strides grow along the layout without overlap, w{pi{r+1}} >= w{pi{r}} * n{pi{r}}. Dense tensors satisfy it with equality.
 * Every other stride layout, such as a step in the first mode or a negative stride, throws std::runtime_error.
 * B is a dense matrix in the layout pib = (1,2) or (2,1) that has nb = (n{C,q}, n{A,q}) elements.
 *
 * @tparam value_t           type of the elements, float or double
 * @tparam size_t            type of the extents, strides and layout elements which is usually std::size_t
 * @tparam parallel_policy   type of the parallelization, one of tlib::ttm::parallel_policy::sequential, parallel_blas,
 *                           parallel_loop, parallel_taskloop, parallel_task, parallel_loop_blas, batched_gemm or combined
 * @tparam slicing_policy    type of the slicing, tlib::ttm::slicing_policy::slice, subtensor or combined
 * @tparam fusion_policy     type of the loop fusion, tlib::ttm::fusion_policy::none, outer or all
 *
 * \param q  mode of the contraction with 1 <= q <= p
 * \param p  order of the tensors A and C with p > 0.
 * \param a  pointer to the first element of A.
 * \param na extents of A. Length of the tuple must be p.
 * \param wa strides of A in elements. Length of the tuple must be p.
 * \param pia layout of A, a permutation of 1,...,p. Length of the tuple must be p.
 * \param b  pointer to the matrix B.
 * \param nb extents of the matrix B. Length of the tuple must be 2.
 * \param pib layout of the matrix B, (1,2) for column-major and (2,1) for row-major. Length of the tuple must be 2.
 * \param c  pointer to the first element of C.
 * \param nc extents of C, equal to na except nc[q-1] = nb[0]. Length of the tuple must be p.
 * \param wc strides of C in elements. Length of the tuple must be p.
 *
 * Loop times BLAS splits (several loop threads that each call a multithreaded gemm) are not supported with
 * OpenBLAS built with pthreads: its thread pool keeps one global thread count and is not reentrant without USE_LOCKING.
 * Build OpenBLAS with OpenMP, or use MKL or BLIS, for parallel_loop_blas.
*/
template<class value_t, class size_t, class parallel_policy, class slicing_policy, class fusion_policy>
inline void ttm(
    parallel_policy ep, slicing_policy sp, fusion_policy fp,
    unsigned const q, unsigned const p,
    const value_t *a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    const value_t *b, size_t const*const nb ,                       size_t const*const pib,
    value_t       *c, size_t const*const nc, size_t const*const wc
	)
{
    using namespace tlib::ttm;

    if(p==0)        throw std::runtime_error("Error in tlib::tensor_times_matrix: input tensor order should be greater zero.");
    if(q==0 || q>p) throw std::runtime_error("Error in tlib::tensor_times_matrix: contraction mode should be greater zero or less than or equal to p.");
    if(a==nullptr) 	throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to input tensor A should not be zero.");
    if(b==nullptr) 	throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to input vector B should not be zero.");
    if(c==nullptr) 	throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to output tensor C should not be zero.");

    if(na==nullptr) throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to input tensor shape vector na should not be zero.");
    if(nb==nullptr) throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to input vector shape vector nb should not be zero.");
    if(nc==nullptr) throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to output tensor shape vector nc should not be zero.");

    if(wa==nullptr) throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to input tensor stride vector wa should not be zero.");
    if(wc==nullptr) throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to output tensor stride vector wc should not be zero.");

    if(pia==nullptr) throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to input tensor permutation vector pia should not be zero.");

    if(pib==nullptr) throw std::runtime_error("Error in tlib::tensor_times_matrix: pointer to the layout vector pib of B should not be zero.");
    if(!detail::is_valid_layout(pib,pib+2  )) throw std::runtime_error("Error in tlib::tensor_times_matrix: layout vector of B is not valid.");

    if(na[q-1] != nb[1]) throw std::runtime_error("Error in tlib::tensor_times_matrix: contraction dimension of A and B are not equal.");
    if(nc[q-1] != nb[0]) throw std::runtime_error("Error in tlib::tensor_times_matrix: free dimension of C and B are not equal.");

    for(unsigned r = 0u; r < p; ++r)
        if(r != q-1 && na[r] != nc[r])
            throw std::runtime_error("Error in tlib::tensor_times_matrix: extents of A and C differ in a mode that is not contracted.");

    if(!detail::is_valid_shape(na,na+p     )) throw std::runtime_error("Error in tlib::tensor_times_matrix: shape vector of A is not valid.");
    if(!detail::is_valid_shape(nc,nc+p     )) throw std::runtime_error("Error in tlib::tensor_times_matrix: shape vector of C is not valid.");
    if(!detail::is_valid_shape(nb,nb+2     )) throw std::runtime_error("Error in tlib::tensor_times_matrix: shape vector of B is not valid.");

    if(!detail::is_valid_layout(pia,pia+p  )) throw std::runtime_error("Error in tlib::tensor_times_matrix: layout vector of A is not valid.");

    if(!detail::is_valid_subtensor_strides(pia, na, wa, p)) throw std::runtime_error("Error in tlib::tensor_times_matrix: stride vector of A is not valid, it must be contiguous but may be cut: stride 1 in the first mode of the layout and no overlap.");
    if(!detail::is_valid_subtensor_strides(pia, nc, wc, p)) throw std::runtime_error("Error in tlib::tensor_times_matrix: stride vector of C is not valid, it must be contiguous but may be cut: stride 1 in the first mode of the layout and no overlap.");

    detail::ttm(ep,sp,fp, q,p,   a,na,wa,pia,   b,nb,pib,  c,nc,wc);
}


/**
 * \brief Implements a mode-q tensor-times-matrix multiplication
 *
 */
template<class value_t, class execution_policy, class slicing_policy, class fusion_policy>
inline auto ttm(std::size_t q,
                ttm::tensor<value_t> const& a,
                ttm::tensor<value_t> const& b,
                execution_policy ep, slicing_policy sp, fusion_policy fp)
{
    auto const p = a.order();

    if(p==0)        throw std::runtime_error("Error in tlib::tensor_times_matrix: input tensor order should be greater zero.");
    if(q==0 || q>p) throw std::runtime_error("Error in tlib::tensor_times_matrix: contraction mode should be greater zero or less than or equal to p.");

    auto nc  = a.shape();
    auto nb  = b.shape();

    nc[q-1]  = nb.at(0);

    auto c   = tensor<value_t>(nc,a.layout());

    ttm( ep, sp, fp,
         q, p,
         a.data().data(), a.shape().data(), a.strides().data(), a.layout().data(),
         b.data().data(), b.shape().data(),                     b.layout().data(),
         c.data().data(), c.shape().data(), c.strides().data());
		
	return c;
}

}

/**
 * \brief Implements a mode-q tensor-times-matrix multiplication
 *
 */
template<class value_t>
inline auto operator*(tlib::ttm::tensor_view<value_t> const& a,  tlib::ttm::tensor<value_t> const& b)
{
    return ttm(a.contraction_mode(), a.get_tensor(),  b,
               tlib::ttm::parallel_policy::combined, tlib::ttm::slicing_policy::combined, tlib::ttm::fusion_policy::all) ;
}
