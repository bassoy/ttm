import unittest
import numpy as np
import ttmpy as tp

class TestTTM(unittest.TestCase):
  
  def test_ttm_mode1(self):
    A = np.arange(3*2*4, dtype=np.float64).reshape(3,2,4)
    B = np.arange(5*3, dtype=np.float64).reshape(5,3)
    D = np.einsum("ijk,xi->xjk", A, B)
    C = tp.ttm(1, A, B)
    self.assertTrue(np.all(C==D))
 
  def test_ttm_mode2(self):
    A = np.arange(3*2*4, dtype=np.float64).reshape(3,2,4)
    B = np.arange(5*2, dtype=np.float64).reshape(5,2)
    D = np.einsum("ijk,xj->ixk", A, B)
    C = tp.ttm(2, A, B)
    self.assertTrue(np.all(C==D))


  def test_ttm_mode3(self):
    A = np.arange(3*2*4, dtype=np.float64).reshape(3,2,4)
    B = np.arange(5*4, dtype=np.float64).reshape(5,4)
    D = np.einsum("ijk,xk->ijx", A, B)
    C = tp.ttm(3, A, B)
    self.assertTrue(np.all(C==D)) 



class TestTTMs(unittest.TestCase): 
  
  def test_ttms_mode1(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(2*6, dtype=np.float64).reshape(6,2), np.arange(4*7, dtype=np.float64).reshape(7,4), np.arange(5*9, dtype=np.float64).reshape(9,5)]
    
    #print(A.shape)
    #print(B[0].shape)
    #print(B[1].shape)
    #print(B[2].shape)
    
    D  = np.einsum("ijkl,yj->iykl", A, B[0])
    D  = np.einsum("ijkl,yk->ijyl", D, B[1])
    D  = np.einsum("ijkl,yl->ijky", D, B[2])   
    
    for order in ["forward", "backward", "optimal"] : #, "backward" , "optimal"
      C = tp.ttms(1, A, B, order)
      self.assertTrue(np.all(C==D))
      
  
 
  def test_ttms_mode2(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(3*6, dtype=np.float64).reshape(6,3), np.arange(4*7, dtype=np.float64).reshape(7,4), np.arange(5*9, dtype=np.float64).reshape(9,5)]

    D  = np.einsum("ijkl,yi->yjkl", A, B[0])
    D  = np.einsum("ijkl,yk->ijyl", D, B[1])
    D  = np.einsum("ijkl,yl->ijky", D, B[2])   

    for order in ["forward", "backward","optimal"] : # , "backward", 
      C = tp.ttms(2, A, B, order)
      self.assertTrue(np.all(C==D))  


  def test_ttms_mode3(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(3*6, dtype=np.float64).reshape(6,3), np.arange(2*7, dtype=np.float64).reshape(7,2), np.arange(5*9, dtype=np.float64).reshape(9,5)]
    
    D  = np.einsum("ijkl,yi->yjkl", A, B[0])
    D  = np.einsum("ijkl,yj->iykl", D, B[1])
    D  = np.einsum("ijkl,yl->ijky", D, B[2])

    for order in ["forward", "backward","optimal"] : # , "backward", "optimal"
      C = tp.ttms(3, A, B, order)
      self.assertTrue(np.all(C==D))  


  def test_ttms_mode4(self):
    A  = np.arange(3*2*4*5, dtype=np.float64).reshape(3, 2, 4, 5)
    B = [np.arange(3*6, dtype=np.float64).reshape(6,3), np.arange(2*7, dtype=np.float64).reshape(7,2), np.arange(4*9, dtype=np.float64).reshape(9,4)]
    
    D  = np.einsum("ijkl,yi->yjkl", A, B[0])
    D  = np.einsum("ijkl,yj->iykl", D, B[1])
    D  = np.einsum("ijkl,yk->ijyl", D, B[2])
    
    for order in ["forward", "backward","optimal"] : # , "backward", "optimal"
      C = tp.ttms(4, A, B, order)
      self.assertTrue(np.all(C==D)) 

    

class TestTTMViews(unittest.TestCase):

  def setUp(self):
    self.full = np.random.default_rng(1).random((5, 6, 7))
    self.b    = [np.random.default_rng(2).random((4, n)) for n in (3, 4, 5)]

  def test_cut_views_without_copy(self):
    # contiguous in the last axis and cut in the others
    for view in (self.full[:3, :4, :], self.full[1:4, 2:6, :5], self.full[:, :, :5]):
      for q in (1, 2, 3):
        b = np.random.default_rng(q).random((4, view.shape[q-1]))
        subs = ["ijk,xi->xjk", "ijk,xj->ixk", "ijk,xk->ijx"][q-1]
        self.assertTrue(np.allclose(tp.ttm(q, view, b), np.einsum(subs, view, b)))

  def test_step_in_last_axis_is_refused(self):
    view = self.full[:, :, ::2]
    with self.assertRaises(ValueError):
      tp.ttm(1, view, np.ones((2, view.shape[0])))

  def test_negative_strides_are_refused(self):
    view = self.full[::-1]
    with self.assertRaises(ValueError):
      tp.ttm(2, view, np.ones((2, view.shape[1])))

  def test_non_contiguous_b_is_refused(self):
    b = np.ones((4, 10))[:, ::2]
    with self.assertRaises(ValueError):
      tp.ttm(1, self.full, b[:, :5])


if __name__ == '__main__':
    unittest.main()
    
    



