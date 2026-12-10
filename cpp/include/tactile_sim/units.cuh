#pragma once
#include <cmath>
struct UnitConstants {
  double length, stress, volume, area, gamma, dhat;
  double shift_max,shift_gain,max_step_disp,repair_target_gap,repair_norm_eps;
  double near_oldgap,near_g0,near_g0_tight,tar_lo,tar_hi,pred_clip,pred_ws_eps;
  double foot_r0,foot_dr,prevtravel_eps,direct_norm_eps,energy_eps_coeff,pivot_eps;
  static constexpr UnitConstants make(double L,double stress,double V,double A,double g){
    return {L,stress,V,A,g,5e-6*L,120./L,600./L,.0002*L,2.5e-6*L,1e-20*L,
       5e-6*L,20e-6*L,2.2e-6*L,1e-6*L,4e-6*L,50e-6*L,1e-30*A,
       .008*L,.002*L,1e-12*L,1e-30*L,1e-14*130000*stress,1e-15/L};
  }
  static constexpr UnitConstants SI(){return make(1,1,1,1,1e12);}
  static constexpr UnitConstants U1(){return make(1000,1e-6,1e9,1e6,1000);}
};
constexpr bool units_close(double a,double b){return (a>b?a-b:b-a)<=1e-12*(1+(a>0?a:-a)+(b>0?b:-b));}
static_assert(units_close(-1.,-1.));
static_assert(units_close(UnitConstants::U1().stress*UnitConstants::U1().volume/UnitConstants::U1().length,1));
static_assert(units_close(UnitConstants::U1().gamma*UnitConstants::U1().dhat*UnitConstants::U1().area,UnitConstants::SI().gamma*UnitConstants::SI().dhat));
static_assert(units_close(UnitConstants::U1().gamma,1e-9*UnitConstants::SI().gamma));
