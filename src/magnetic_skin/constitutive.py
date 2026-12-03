"""Reference-volume hyperelastic energy, PK1 stress and consistent tangent.

Stable law: Smith, de Goes & Kim (2018), equations 14/18 and section 3.4.
Inputs mu/lambda always retain their physical small-strain Lamé meanings.
"""
import numpy as np


def response(f, mu, lam, stable, tangent=False):
    f = np.asarray(f, float)
    j = np.linalg.det(f)
    if np.any(j <= 0) or not np.all(np.isfinite(f)):
        raise ValueError("inverted or nonfinite deformation gradient")
    invt = np.swapaxes(np.linalg.inv(f), -1, -2)
    cof = j[:, None, None]*invt
    ic = np.sum(f*f, axis=(1, 2))
    stable = np.asarray(stable, bool)
    mh, lh = 4*mu/3, lam+5*mu/6
    a = mh*(1-1/(ic+1))
    b = lh*(j-1)-.75*mh
    w_stable = .5*mh*(ic-3-np.log((ic+1)/4)) + .5*lh*(j-1)**2-.75*mh*(j-1)
    logj = np.log(j)
    w_log = .5*mu*(ic-3)-mu*logj+.5*lam*logj**2
    p_stable = a[:, None, None]*f+b[:, None, None]*cof
    p_log = mu[:, None, None]*f+(lam*logj-mu)[:, None, None]*invt
    w = np.where(stable, w_stable, w_log)
    p = np.where(stable[:, None, None], p_stable, p_log)
    if not tangent:
        return w, p
    c = np.empty((len(f), 9, 9))
    for k, d in enumerate(np.eye(9).reshape(9, 3, 3)):
        contraction = np.einsum('eij,ij->e', invt, d)
        dinvt = -invt @ d.T @ invt
        dcof = j[:, None, None]*(contraction[:, None, None]*invt+dinvt)
        dj = j*contraction
        da = 2*mh*np.einsum('eij,ij->e', f, d)/(ic+1)**2
        ds = (a[:, None, None]*d+da[:, None, None]*f+
              (lh*dj)[:, None, None]*cof+b[:, None, None]*dcof)
        dl = (mu[:, None, None]*d+(lam*contraction)[:, None, None]*invt+
              (lam*logj-mu)[:, None, None]*dinvt)
        c[:, :, k] = np.where(stable[:, None, None], ds, dl).reshape(-1, 9)
    return w, p, .5*(c+np.swapaxes(c, 1, 2))
