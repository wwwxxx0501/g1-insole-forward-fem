import unittest,numpy as np
from task_scoring import insertion,harness,grip
class Scoring(unittest.TestCase):
 def test_insertion_wrong_alignment(self):
  corners=np.array([[x+.002,y,-.006] for x in [-.006,.006] for y in [-.0025,.0025]])
  self.assertFalse(insertion(corners,np.zeros(3),[.0061,.0026],0,0,np.array([[0,0,4],[0,0,4]]))['passed'])
 def test_insertion_valid(self):
  corners=np.array([[x,y,-.006] for x in [-.006,.006] for y in [-.0025,.0025]])
  self.assertTrue(insertion(corners,np.zeros(3),[.0061,.0026],0,0,np.array([[0,0,4],[0,0,4]]))['passed'])
 def test_cable_lift_without_grip(self):
  r=[dict(individual_pad_load_N=[2,2],min_d_mm=.001,hand_position_m=[0,0,0])]+[dict(individual_pad_load_N=[0,0],min_d_mm=20,hand_position_m=[0,0,.035])]*1000
  self.assertFalse(harness(r)['passed'])
 def test_unknown_task_never_passes(self):
  self.assertFalse(grip([{}],True,'new_unknown')['passed'])
if __name__=='__main__':unittest.main()
