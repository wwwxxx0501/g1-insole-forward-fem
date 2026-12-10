#pragma once
#include <cmath>
// The force is phi*t and its Jacobian is phi*I - psi*t*t^T.
struct SlipPotential {double energy, phi, psi;};
#ifdef __CUDACC__
__host__ __device__
#endif
inline SlipPotential cubic_stick_potential(double squared_slip,double epsilon) {
    const double x=sqrt(squared_slip);
    if(x<epsilon) {
        const double inv=1./epsilon;
        return {squared_slip*inv*(1.-x*inv/3.), (2.-x*inv)*inv,
                x>1.e-30 ? inv*inv/x : 0.};
    }
    const double inv=1./x;
    return {x-epsilon/3.,inv,inv*inv*inv};
}
