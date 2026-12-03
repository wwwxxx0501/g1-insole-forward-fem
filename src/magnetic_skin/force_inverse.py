"""Learnable reference-area traction decoder and noise-aware force diagnostics.

Tractions are Pa, forces N, positions m, and Hall inputs calibrated delta Tesla.
No contact count, shape, or location is required by the decoder. Training data
must cover the intended loading distribution; this is not a uniqueness claim.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


def traction_grid(patches, size_m=.015, cells=50, subsamples=4):
    """Cell-averaged reference traction, normalized on the clipped membrane.

    Subcell integration preserves each supplied resultant exactly. This output
    grid is independent of the FEM nodes and does not use displacement truth.
    """
    step = size_m / cells
    axis = (np.arange(cells) + .5) * step - size_m / 2
    xy = np.array([(x, y) for y in axis for x in axis])
    offset = ((np.arange(subsamples) + .5) / subsamples - .5) * step
    offsets = np.array([(x, y) for y in offset for x in offset])
    points = xy[:, None] + offsets
    area = np.full(len(xy), step**2)
    traction = np.zeros((len(xy), 3))
    for patch in patches:
        density = patch.weights(points.reshape(-1, 2)).reshape(len(xy), -1).mean(1)
        integral = density @ area
        if integral <= 0:
            raise ValueError('unresolved or outside traction patch')
        traction += density[:, None] / integral * np.asarray(patch.force_n)
    return xy, area, traction


def force_metrics(prediction_pa, truth_pa, area_m2, mask=None):
    """Per-case relative field L2 and resultant error; no pooled-energy hiding.

    Near-zero true resultants are reported with an absolute error and a null
    relative error, rather than a denominator chosen to manufacture a pass.
    """
    p, t = np.asarray(prediction_pa), np.asarray(truth_pa)
    if p.ndim == 2:
        p, t = p[None], t[None]
    area = np.asarray(area_m2) * (1 if mask is None else np.asarray(mask))
    norm = np.sqrt(np.einsum('nqi,nqi,q->n', t, t, area))
    err = np.sqrt(np.einsum('nqi,nqi,q->n', p-t, p-t, area))
    true_f = np.einsum('nqi,q->ni', t, area)
    pred_f = np.einsum('nqi,q->ni', p, area)
    ferr = np.linalg.norm(pred_f-true_f, axis=1)
    fnorm = np.linalg.norm(true_f, axis=1)
    def summarize(e, n, zero_tol):
        valid = n > zero_tol
        r = e[valid] / n[valid]
        return dict(n=int(len(e)), nonzero_n=int(valid.sum()),
                    median=float(np.median(r)) if len(r) else None,
                    p95=float(np.quantile(r, .95)) if len(r) else None,
                    maximum=float(r.max()) if len(r) else None,
                    pass_fraction=float(np.mean(r <= .1)) if len(r) else None,
                    all_pass=bool(valid.all() and np.all(r <= .1)))
    return dict(field=summarize(err, norm, 1e-12),
                resultant=summarize(ferr, fnorm, 1e-9),
                resultant_absolute_error_n=ferr.tolist(),
                field_absolute_l2_pa_m=err.tolist(),
                field_relative=[float(e/n) if n>1e-12 else None for e,n in zip(err,norm)])


class TractionDecoder:
    """Area-weighted POD + linear/radial kernel regression, fit only on train.

    A complete model is saved as non-pickle NPZ, including sensor order, grid,
    training normalization, and force basis. Retrain with measured paired data
    using the same interface; there are no embedded indenter parameters.
    ``zero_anchor=True`` imposes zero force at an unloaded, calibrated Hall
    baseline using a positive-semidefinite anchored kernel. It is not suitable
    for recovering an unknown preload that was subtracted with the baseline.
    """
    def __init__(self, rank=64, kernel='rbf', length=1., ridge=1e-3, zero_anchor=False):
        if kernel not in ('linear', 'rbf') or rank < 1 or ridge <= 0 or length <= 0:
            raise ValueError('invalid decoder settings')
        self.rank, self.kernel, self.length, self.ridge = rank, kernel, length, ridge
        self.zero_anchor = bool(zero_anchor)

    def fit(self, delta_t, traction_pa, area_m2, positions_m, xy_m):
        b, y = np.asarray(delta_t, float), np.asarray(traction_pa, float)
        self.positions_m, self.xy_m = np.asarray(positions_m), np.asarray(xy_m)
        self.area_m2 = np.asarray(area_m2, float)
        if (b.ndim != 3 or b.shape[1:] != self.positions_m.shape or y.shape != (len(b), len(self.area_m2), 3)
                or len(b) < 2 or np.any(self.area_m2 <= 0)
                or not all(np.isfinite(a).all() for a in (b, y, self.area_m2))):
            raise ValueError('invalid training arrays')
        x = b.reshape(len(b), -1)
        self.xmean = x.mean(0)
        self.xscale = np.maximum(x.std(0), 1e-7)
        self.xtrain = (x-self.xmean)/self.xscale / np.sqrt(x.shape[1])
        self.weights = np.repeat(np.sqrt(self.area_m2), 3)
        flat = y.reshape(len(y), -1)
        self.ymean = np.zeros(flat.shape[1]) if self.zero_anchor else flat.mean(0)
        # Eigenproblem in sample space avoids a large full feature SVD.
        centered = (flat-self.ymean)*self.weights
        eig, vectors = np.linalg.eigh(centered@centered.T)
        take = np.argsort(eig)[::-1]
        take = take[eig[take] > max(eig.max()*1e-12, 1e-20)][:self.rank]
        self.basis = vectors[:, take].T@centered / np.sqrt(eig[take])[:, None]
        coefficients = centered@self.basis.T
        gram = self._kernel(self.xtrain, self.xtrain)
        self.alpha = cho_solve(cho_factor(gram+self.ridge*np.eye(len(gram))), coefficients)
        return self

    def _kernel(self, a, b):
        if self.zero_anchor:
            zero=-self.xmean/self.xscale/np.sqrt(self.xmean.size)
            if self.kernel=='linear':
                return (a-zero)@(b-zero).T
            scale=2*self.length**2
            return (np.exp(-cdist(a,b,'sqeuclidean')/scale)
                    -np.exp(-np.sum((a-zero)**2,axis=1)/scale)[:,None]
                    -np.exp(-np.sum((b-zero)**2,axis=1)/scale)[None,:]+1)
        return a@b.T if self.kernel == 'linear' else np.exp(-cdist(a, b, 'sqeuclidean')/(2*self.length**2))

    def predict(self, delta_t):
        b = np.asarray(delta_t, float)
        single = b.ndim == 2
        if single:
            b = b[None]
        if b.shape[1:] != self.positions_m.shape or not np.isfinite(b).all():
            raise ValueError('Hall channel shape/order must match saved positions')
        x = (b.reshape(len(b), -1)-self.xmean)/self.xscale/np.sqrt(self.xmean.size)
        c = self._kernel(x, self.xtrain)@self.alpha
        out = (self.ymean+c@self.basis/self.weights).reshape(len(b), -1, 3)
        return out[0] if single else out

    def project(self, traction_pa):
        y = np.asarray(traction_pa)
        z = (y.reshape(-1, self.ymean.size)-self.ymean)*self.weights
        return (self.ymean+(z@self.basis.T)@self.basis/self.weights).reshape(y.shape)

    def save(self, path):
        arrays = {k: v for k, v in vars(self).items()}
        arrays['schema'] = 'traction_decoder_v1'
        np.savez_compressed(Path(path), **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if str(f['schema']) != 'traction_decoder_v1':
                raise ValueError('unsupported decoder schema')
            model = cls(int(f['rank']), str(f['kernel']), float(f['length']), float(f['ridge']))
            for key in f.files:
                if key not in ('schema', 'rank', 'kernel', 'length', 'ridge'):
                    setattr(model, key, f[key].copy())
        return model


def force_observability(field_jacobian_t, traction_jacobian_pa, area_m2,
                        sigma_t, reference_norm, mask=None):
    """Noise-whitened derivative in orthonormal relative-traction coordinates.

    A unit coordinate vector has the reference field's area-L2 traction norm.
    Singular >= 10 (30) means a 10% perturbation yields SNR >= 1 (3).
    The unregularized noise floor is undefined if any force direction is null.
    """
    g = np.asarray(traction_jacobian_pa)
    area = np.asarray(area_m2) * (1 if mask is None else np.asarray(mask))
    weighted = g.reshape(-1, g.shape[-1])*np.repeat(np.sqrt(area), 3)[:, None]
    _, s, vt = np.linalg.svd(weighted, full_matrices=False)
    keep = s > max(s[0]*1e-10, 1e-20)
    transform = vt[keep].T/s[keep]*reference_norm
    j = np.asarray(field_jacobian_t).reshape(-1, g.shape[-1])@transform
    j /= np.asarray(sigma_t).reshape(-1, 1)
    _, sv, v = np.linalg.svd(j, full_matrices=True)
    sv = np.pad(sv, (0, max(0, transform.shape[1]-len(sv))))
    rank = int(np.sum(sv > max(sv[0]*1e-9, 1e-12)))
    full = rank == transform.shape[1]
    return dict(force_dimension=int(transform.shape[1]), channels=len(j), numerical_rank=rank,
                rank_10pct_snr1=int(np.sum(sv >= 10)), rank_10pct_snr3=int(np.sum(sv >= 30)),
                singular_values=sv.tolist(),
                relative_noise_rms=float(np.sqrt(np.sum(sv**-2))) if full else None), transform@v[-1]
