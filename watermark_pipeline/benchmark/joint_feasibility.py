"""Bounded spatial–spectral feasibility search for the unchanged blind decoder.

The spectral step computes the numerical cone projection for fixed parity cells and
positive scale floor (variable phases use the nearest radial direction).
The spatial step is a feasible priced integer proximal realization, NOT an
exact projection onto the coupled budget set. The reflected iteration is a
heuristic; no global convergence or universal success is asserted.
"""
import numpy as np
from scipy.fft import irfft2, rfft2
from .conic import cone, _shift
from .integer_projection import budget_realization, refill_budget
from .fast_runtime import deadline_reached


def _project_band(m, r, lo, hi, unit, floor):
    x, y, a = cone(m, r, lo, hi, unit)
    if a < floor:
        a = floor
        sr = np.sort(r); pre = np.r_[0., np.cumsum(sr)]
        tau = _shift(sr, pre, len(r)*unit*a)
        y = np.maximum(r+tau, 0.)
        x = np.clip(m, a*lo, a*hi)
    return x, y, a


def spectral_project(s, p, centres, guard, floors, phase_seed):
    """Project only observed banks; all other FFT bins are left unchanged."""
    from .proposal import _BAND_REFS
    out = s.copy(); ix = p._index_tuple
    for g, ri in enumerate(_BAND_REFS):
        q = p._carrier_groups[g]
        if not len(q): continue
        ci = (ix[0][q], ix[1][q]); v, ref = s[ci], s[ri]
        m, r = abs(v), abs(ref)
        lo = np.maximum(0., centres[q]-p.delta[q]/2+guard[q])
        hi = centres[q]+p.delta[q]/2-guard[q]
        x, y, _ = _project_band(m, r, lo, hi, p._band_units[g], floors[g])
        out[ci] = x*np.divide(v, m, out=phase_seed[ci].copy(), where=m>1e-14)
        out[ri] = y*np.divide(ref, r, out=phase_seed[ri].copy(), where=r>1e-14)
    return out


def select_cells(s, p, bits, guard, floors, ratios=(.45,.60,.75,.85,.95,1.,1.05,1.15,1.30,1.50,1.8)):
    """Independent bandwise search over parity-compatible cells.

    Minimize the continuous spectral displacement among sampled cell sets.
    The cone projection is conditional on the selected cells; this is not
    a global minimizer over the nonconvex union of cones.
    """
    from .proposal import _BAND_REFS, project
    ix = p._index_tuple
    centres = np.empty_like(p.delta)
    for g, ri in enumerate(_BAND_REFS):
        q = p._carrier_groups[g]
        if not len(q): continue
        m = abs(s[ix[0][q], ix[1][q]])
        r = abs(s[ri]); unit = p._band_units[g]
        a0 = max(float(r.mean()/unit), floors[g])
        best = None
        for ratio in ratios:
            a = max(a0*ratio, floors[g])
            t = project(m/a, bits[q], p.delta[q], guard[q], guard[q])
            c = np.floor(t/p.delta[q]+.5)*p.delta[q]
            lo = np.maximum(0., c-p.delta[q]/2+guard[q]); hi = c+p.delta[q]/2-guard[q]
            x,y,_ = _project_band(m,r,lo,hi,unit,floors[g])
            cost = float(np.sum((x-m)**2)+np.sum((y-r)**2))
            if best is None or cost < best[0]: best = cost,c
        centres[q] = best[1]
    return centres


def repair(model, host, original, bits, hard, max_steps=24, extended_steps=80):
    """Try a fixed finite search; return only independently certified images.

    Use the actual realized image as the diagnostic target on success, so
    continuous energy is the realized achromatic perturbation energy, not a
    claim about the preceding (possibly infeasible) relaxed iterate.
    """
    from .proposal import ROOT3, scales, raw_bands, project, parity, spectrum, rgb_sse
    p = model.profile; ix = p._index_tuple; hard = int(np.floor(hard))
    if p.metadata.get('chart') != 'bandwise' or hard < 0: return None
    hostsum = host.sum(axis=2, dtype=np.uint16).astype(float)
    seed = np.random.default_rng(4819)
    phase_seed = np.exp(2j*np.pi*seed.random(original.shape))
    a0 = raw_bands(original)/p._band_units
    # Try ordinary cells and nearby parity-compatible cells from alternative
    # positive-scale initializations. This is an encoder-only search; the
    # receiver uses precisely the original public normalization and parity.
    attempts = 0
    # Preserve the four original restarts; only extend when they fail.
    # Alternate lower guards and positive floors without changing the decoder.
    settings = [(1.,.20,.04,False),(.90,.12,.06,False),(1.10,.12,.06,False),(1.,.28,.10,False)]
    settings += [(1.,f,minimum,True) for f,minimum in ((.08,.01),(.04,.005),(.02,.002),(.12,.005))]
    for ratio, fraction, minimum, adaptive in settings:
        if deadline_reached(): return None
        floors = (np.maximum(a0*.03, minimum) if adaptive else
                  np.maximum(np.minimum(a0*.35,.06), minimum))
        scale = np.maximum(a0*ratio, floors)
        guard = p.delta*fraction
        t = project(abs(original[ix])/scale[p._band_groups], bits, p.delta, guard, guard)
        centres = np.floor(t/p.delta+.5)*p.delta
        if adaptive:
            centres = select_cells(original,p,bits,guard,floors)
        u = np.zeros(host.shape[:2], dtype=float)
        best_err = len(bits)+1
        best_u = u.copy()
        for j in range(extended_steps if adaptive else max_steps):
            if deadline_reached(): return None
            # Reflected splitting: projection in spectral coordinates followed
            # by a budget-feasible integer proximal step in spatial coordinates.
            f = original + rfft2(u, norm='ortho', workers=1)
            # Periodic reselection is a heuristic nonconvex search, not a
            # projection onto a fixed convex set. Keep most steps fixed-cell.
            if adaptive and j and j % 10 == 0:
                centres = select_cells(f,p,bits,guard,floors,ratios=(.85,1.,1.15))
            target = spectral_project(f,p,centres,guard,floors,phase_seed)
            v = irfft2(target-original,s=host.shape[:2],norm='ortho',workers=1)
            desired = 2*v-u
            y, actual, clip = budget_realization(host,desired,hard)
            if adaptive: y,actual = refill_budget(host,desired,y,actual,hard)
            field = (y.sum(axis=2,dtype=np.uint16).astype(float)-hostsum)/ROOT3
            observed = spectrum(y); z = abs(observed[ix])/scales(observed,p)
            err = int(np.count_nonzero(parity(z,p.delta)!=bits)); attempts += 1
            initial = err if j==0 else initial
            if err == 0 and actual <= hard and rgb_sse(host,y)<=hard and np.array_equal(parity(model.observe(y),p.delta),bits):
                energy = float(np.sum(field*field))
                # No conic energy-saving comparison is claimed for this branch.
                return y,z,clip,energy,dict(effective_continuous_budget=hard,effective_budget_fraction=1.,reserve_retries=0,initial_clean_errors=initial,correction_attempts=attempts,accepted_corrections=0,fixed_reference_sse=None,projection_energy_saved=None,projection_geometry='conic',realized_clean_errors=0,integer_certified=True,direct_repair=True,joint_feasibility=True,repair_guard_fraction=fraction,repair_scale_seed=ratio,joint_iterations=attempts,diagnostic_target='realized_integer_spectrum',adaptive_cell_search=adaptive)
            u += .85*(field-v)
            if adaptive:
                if err < best_err:
                    best_err = err; best_u = u.copy()
                elif j % 20 == 19:
                    # Deterministic restart around the best iterate rather than
                    # continuing a long divergent reflected trajectory.
                    u = .75*best_u + .25*field
            # Bound the search iterate (not an output feasibility certificate).
            n2 = float(np.sum(u*u))
            if n2>4*hard and n2>0: u *= np.sqrt(4*hard/n2)
    return None
