"""Coordinate/sign checks for the displayed physical quantities."""
import unittest
import numpy as np
from render_videos import force_chart_series
class PlotValues(unittest.TestCase):
 def test_fr3_world_support_is_not_normal_clamp(self):
  R=np.array([[0,0,1],[1,0,0],[0,1,0]],float)
  frames=np.array([[R,R@np.diag([-1,1,-1])]])
  w=np.zeros((1,2,6));w[0,:,1]=-.73575;w[0,:,2]=-4.
  np.testing.assert_allclose(force_chart_series('fr3',w,frames),[[4,4,1.4715]],rtol=0,atol=1e-12)
 def test_g1_support_is_sum_of_world_vertical_loads(self):
  w=np.zeros((1,2,6));w[0,:,2]=[100,200]
  np.testing.assert_array_equal(force_chart_series('g1',w),[[100,200,300]])
if __name__=='__main__':unittest.main()
