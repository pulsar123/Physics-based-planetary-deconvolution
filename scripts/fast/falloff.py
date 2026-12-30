"""falloff: brightness of a globe towards its limb, rebuilt from known physics (step "limb" of post.py).
Light scattered by a globe: mu0^k mu^(k-1) (Minnaert), mu0 / mu = cosine of the height of the Sun / the observer above the ground, both exactly known for the date (ephemeris: directions, flattening, phase).  k by zones of latitude, and the belts (brightness by latitude), are measured in the picture itself.
No synthetic picture takes part.  What follows the limb over a long arc and is neither fall-off nor belt cannot belong to the planet: it is taken out.  Detail shorter than the arc (storms, belts crossing the limb) stays.
Left alone: rings, their shadow, the night side, the edge itself (how sharp the limb is stays what the frames say)."""
import numpy as np, torch, limbsmooth as ls, edgering as er; from scipy import ndimage as ndi
ARC = 25.            # half length of the arc that must show the same thing, degrees; the median over it counts, so that single storms do not
SURE = .7            # and only as far as it is this many times larger than its own uncertainty (scatter between pieces of 6 degrees)
IN = 3.              # closer to the limb than this (camera pixels x 5.24 per telescope limit) the correction keeps its value, out over the edge: the edge changes its height, not its shape or sharpness
DEEP = (24., 32.)    # and ends between these (same unit): ringing fades with the distance from its edge, storms and errors of the law do not
ROUNDS, FREE, COVER = 1, 12., .3          # rounds (more did not help on the known truth); closer to the limb than FREE (camera px) the picture counts less for fall-off and belts; part of the arc that must be free of rings and shadow
BELTS, STIFF = 90, 2e-5          # points of the curve brightness against latitude, and how strongly it is kept smooth: stiffer (2e-3) smeared the belts, and the error landed at the limb
MOST = .08           # largest correction, part of the local brightness
RIM = (10., 16.); RIMMOST = .6; DIM = .12          # where the wide correction does not hold (Jupiter: haze, storms), a narrow bright rim is still taken out: depth (same unit as DEEP), largest correction, and brightness (part of the middle of the disk) below which an excess is measured against this instead of the law (night edge)
RIMSEEN = .05       # height of a rim (share of the brightness) from which on its colour is evened fully
SOFTEST = 7.         # widest edge tried (fwhm, same unit)
PORTION = 1000000      # pixels of the big tables at a time
def globe(planet, utc, P, pix, unit, mirror, tilt):          # geometry on the picture P: Globe, u, v (radii), distance inside the limb (px), centre
    gl, g = er.globe_of(planet, utc, mirror=mirror); R = float(g['ang_radius_arcsec']/pix); a = ndi.gaussian_filter(P, 1.7*unit); clear = lambda u, v: gl.bare(u, v, .06) | (~gl.ringzone(u, v, .08) & (np.hypot(u, v/gl.pol) >= 1))
    b = ndi.gaussian_filter(P, 3*unit) > .5*np.percentile(a, 99.5); p, sc = ls.outline(a, (*ls.middle(b, R, tilt, gl), R), tilt, gl.pol, clear, R, gl=gl, blur=4.*unit, strip=min(.2, 12.*unit/R)); u, v = ls.sky2body(P.shape, p, tilt, gl.pol); return gl, u, v, (1 - np.hypot(u, v/gl.pol))*p[2], p, sc
def between(la, lo, hi, n): j = np.clip((la - lo)/(hi - lo)*(n - 1), 0, n - 1.001); i = j.astype(int); return i, j - i          # the two points of a curve on both sides of a place, share of the second one
def knots(la, lo, hi, n): j = np.clip((la - lo)/(hi - lo)*(n - 1), 0, n - 1.001); i = j.astype(int); F = np.zeros((len(la), n)); r = np.arange(len(la)); F[r, i] = 1 - j + i; F[r, i + 1] = j - i; return F
def gpu(a): return torch.as_tensor(a, device='cuda')
def blurred(Z, fw):          # Gaussian, on the graphics card; the same numbers as scipy.ndimage.gaussian_filter
    t = Z if torch.is_tensor(Z) else gpu(np.asarray(Z, np.float64)); s = fw/2.3548; n = int(4*s + .5); k = torch.exp(-.5*(torch.arange(-n, n + 1, device=t.device, dtype=t.dtype)/s)**2); k = k/k.sum()
    for ax in (0, 1): L = t.shape[ax]; i = torch.arange(-n, L + n, device=t.device) % (2*L); i = torch.where(i < L, i, 2*L - 1 - i); q = t.index_select(ax, i); q = q if ax else q.mT; t = torch.nn.functional.conv1d(q[:, None], k[None, None])[:, 0]; t = t if ax else t.mT          # edge: mirrored
    return t if torch.is_tensor(Z) else t.cpu().numpy()
def edge(P, near, d, dark, law, wide, unit):          # -> softness of the limb and its place against the calculated one that fit best
    P, n, d, dark, law, wide = [gpu(q) for q in (P, near, d, dark, law, wide)]; full = torch.where(d > .5*unit, law, wide).double(); p = P[n].double(); b = (float('inf'),)
    for f in np.arange(1.5, SOFTEST + .1, .5)*unit:
        for t in np.arange(-1., 1.01, .25)*unit: b = min(b, (float((p - blurred(torch.where((d > t) & ~dark, full, 0.), f)[n]).square().mean()), f, t))
    return b[1:]
def rebuild(P, geo, unit, width=1.):          # -> factor (picture x factor), dictionary.  Several rounds: the band itself bends the first fit of fall-off and belts
    f, first = np.ones_like(P), None
    for _ in range(ROUNDS): f, q = once(P, P*f, geo, unit, DEEP=tuple(width*v for v in DEEP)); first = first or q['top']          # fall-off and belts from the corrected picture, the correction always from the original: nothing adds up
    if abs(q['shift']) > .95*unit: return np.ones_like(P), dict(q, why='the calculated limb does not fit this picture (place)')
    if q['top'] <= .97*MOST: return f, dict(q, first=first)
    if q['fw'] > (SOFTEST - .1)*unit or abs(q['shift']) > .6*unit: return np.ones_like(P), dict(q, why='the law does not describe the limb of this picture')
    f, q = once(P, P, geo, unit, RIMMOST, tuple(width*v for v in RIM), True)          # Jupiter: storms and haze, no gain from the wide correction and on the simulation harm; a rim brighter than the law, just inside the limb, is a fault of the picture on any planet
    return (np.ones_like(P), dict(q, why='the correction would reach its limit: the law does not hold here')) if q['top'] > .97*RIMMOST or q['top'] < MOST else (f, dict(q, first=first, rim=True))
def even(V, F, geo, unit, width, rgb, lum):          # V: colours, F: their factors after the rim was taken out -> factors that also take out its colour
    """the three colours have rims of different height and width, so a thin coloured line is left.  Where a rim was found, the colour (red and blue against green, mean over ARC along the limb) is led on from just inside the zone out to the edge; brightness stays"""
    gl, u, v, d, p, _ = geo; r, g, b = rgb; az = np.arctan2(v/gl.pol, u) % (2*np.pi); own = gl.bare(u, v, 2.5*unit/p[2], zone=False) & (gl.sun(u, v) > .02); a, z = RIM[0]*width*unit, RIM[1]*width*unit; st = .5*unit; nd, nt = int(1.8*z/st) + 1, 120; m = own & (d > 0) & (d < (nd - 1)*st); i, j = (az[m]/(2*np.pi)*nt).astype(int) % nt, (d[m]/st).astype(int)
    S = []
    for k in rgb: t = np.zeros((nt, nd)); np.add.at(t, (i, j), (V[k]*F[k])[m]); S.append(ndi.gaussian_filter1d(ndi.gaussian_filter1d(t, ARC/2/3, axis=0, mode='wrap'), .7, axis=1, mode='nearest'))
    low = np.zeros((nt, nd)); np.add.at(low, (i, j), np.maximum(1 - F[g], 0)[m]); n = np.zeros((nt, nd)); np.add.at(n, (i, j), 1.); w = np.clip((low/np.maximum(n, 1)).max(1)/RIMSEEN, 0, 1); w = ndi.gaussian_filter1d(w, 2., mode='wrap')[:, None]          # only where there was a rim
    dd = (np.arange(nd) + .5)*st; ref = (dd > 1.05*z) & (dd < 1.7*z); t = np.clip((z - dd)/(z - a), 0, 1); t = t*t*(3 - 2*t); C = []
    for s in (S[0], S[2]): q = s/np.maximum(S[1], 1e-9); C.append(1 + np.clip(s[:, ref].sum(1, keepdims=True)/np.maximum(S[1][:, ref].sum(1, keepdims=True), 1e-9)/np.maximum(q, 1e-9) - 1, -.5, .5)*t*w*(S[1] > 0))
    on = (own | (d <= 0) & ~gl.ringzone(u, v, .02)) & (d < z) & (d > -8*unit); at = [az[on]/(2*np.pi)*nt - .5, np.clip(d[on]/st - .5, 0, None)]; fade = np.clip(ndi.distance_transform_edt(gl.bare(u, v, .3*unit/p[2], zone=False) | (d <= 0))[on]/(2*unit), 0, 1); c = [1 + (ndi.map_coordinates(q, at, order=1, mode='grid-wrap') - 1)*fade for q in C]
    o = F.copy(); x = [V[k][on]*F[k][on] for k in rgb]; l0 = lum[0]*x[0] + lum[1]*x[1] + lum[2]*x[2]; l1 = lum[0]*x[0]*c[0] + lum[1]*x[1] + lum[2]*x[2]*c[1]; h = np.clip(l0/np.where(np.abs(l1) > 1e-9, l1, 1e-9), .5, 2); o[r][on] *= c[0]*h; o[g][on] *= h; o[b][on] *= c[1]*h; return o
def once(P0, P, geo, unit, MOST=MOST, DEEP=DEEP, rim=False):          # -> factor (picture x factor), dictionary.  P: one colour (H, W); unit: px of P per camera px of the reference telescope
    gl, u, v, d, p, sc = geo; r = np.hypot(u, v/gl.pol); body = r < 1; mu = np.sqrt(np.clip(1 - r*r, 1e-4, 1)); m0 = np.clip(gl.sun(u, v), 0, 1); lit = body & (m0 > .02); x, y, z, _ = gl.body(u, v); la = np.arctan2(z, np.hypot(x, y)); lo, hi = la[lit].min(), la[lit].max(); lev = np.median(P[lit & (r < .6)])
    use = gl.bare(u, v, 2.5*unit/p[2], zone=False) & (d > 3*unit) & (P > .05*lev); nb = BELTS; nk = 7; lm = .5*(np.log(np.maximum(m0, .02)) + np.log(mu)); b0 = -np.log(mu)          # log I = belts + k (log mu0 + log mu) - log mu
    m_ = nb + nk
    def rows(ix): a, t = between(la.flat[ix], lo, hi, nb); b, u_ = between(la.flat[ix], lo, hi, nk); l = 2*lm.flat[ix]; return (a, a + 1, nb + b, nb + b + 1), (1 - t, t, l*(1 - u_), l*u_)          # table (pixels, m_) with four entries per pixel: places, values
    value = lambda ix, c: sum(c[i]*v for i, v in zip(*rows(ix))); D = np.zeros((nb - 2, nb + nk)); [D.__setitem__((i, slice(i, i + 3)), [1, -2, 1]) for i in range(nb - 2)]; D2 = np.zeros((nk - 1, nb + nk)); [D2.__setitem__((i, slice(nb + i, nb + i + 2)), [1, -1]) for i in range(nk - 1)]
    at = np.flatnonzero(use); n = len(at); w = np.clip(d.flat[at]/(FREE*unit), .3, 1); parts = lambda ix: [ix[i:i + PORTION] for i in range(0, len(ix), PORTION)];          # in portions: a large picture has millions of pixels
    N = lambda t: sum(sum(np.bincount(a, v*(t[k*PORTION:k*PORTION + len(i)]*w[k*PORTION:k*PORTION + len(i)]), m_) for a, v in zip(*rows(i))) for k, i in enumerate(parts(at)))
    def square(i, w): I, V = rows(i); return sum(np.bincount(a*m_ + b, p*q*w, m_*m_) for a, p in zip(I, V) for b, q in zip(I, V)).reshape(m_, m_)
    C = sum(square(i, w[k*PORTION:k*PORTION + len(i)]) for k, i in enumerate(parts(at))) + (D.T @ D)*STIFF*n + (D2.T @ D2)*3e-2*n + np.eye(nb + nk)*1e-6*n; head = np.ones_like(P); q = None
    for it in range(4):          # law -> its picture with the sharp edge, blurred like ours -> what the blur does near the limb is taken into account
        c = np.linalg.solve(C, N(np.log(P[use]/head[use]) - b0[use])); law = np.zeros_like(P); law[lit] = np.exp(np.concatenate([value(i, c) for i in parts(np.flatnonzero(lit))]) + b0[lit]); law = np.minimum(law, 1.5*lev)
        if q is None:          # softness of our limb and its place against the calculated one (haze, half a pixel): both from the picture
            near = (gl.bare(u, v, 3*unit/p[2], zone=False) | (~gl.ringzone(u, v, .08) & ~body)) & (abs(d) < 4*unit); full = np.where(d > -4*unit, np.where(lit, law, 0), 0); ix = ndi.distance_transform_edt(~(lit & (d > .5*unit)), return_distances=False, return_indices=True); wide = law[tuple(ix)]; dark = body & ~lit
            q, sh = edge(P, near, d, dark, law, wide, unit)
        drawn = np.where((d > sh) & ~(body & ~lit), np.where(d > .5*unit, law, law[tuple(ix)]), 0); head = np.where(lit, np.clip(blurred(drawn, q)/np.maximum(law, 1e-9), .3, 1.5), 1.)
    e = np.where(use, (P0 - law*head)/np.maximum(law*head, DIM*lev if rim else 1e-9), 0.)
    nt = 360; dd = np.arange(0, DEEP[1]*unit + (4*unit if rim else 1), .5*unit); az = np.arctan2(v/gl.pol, u) % (2*np.pi); m = use & (d > 0) & (d < dd[-1]); it, jd = (az[m]/(2*np.pi)*nt).astype(int) % nt, np.clip((d[m]/(.5*unit) + .5).astype(int), 0, len(dd) - 1); S = np.zeros((nt, len(dd))); W = S.copy(); np.add.at(S, (it, jd), e[m]); np.add.at(W, (it, jd), 1.)
    f = lambda a, s: ndi.gaussian_filter1d(ndi.gaussian_filter1d(a, s, axis=0, mode='wrap'), .8, axis=1, mode='nearest'); s_, w_ = f(S, 2.), f(W, 2.); full = max(float(np.median(w_[w_ > 0])), 1e-6) if (w_ > 0).any() else 1.; piece = np.where(w_ > .3*full, s_/np.maximum(w_, 1e-9), np.nan)[::3]; n3 = len(piece); h = int(round(ARC/3)); M = np.zeros((n3, len(dd)))          # pieces every 3 degrees
    for a in range(n3):
        q_ = piece[np.arange(a - h, a + h + 1) % n3]; ok = np.isfinite(q_); cnt = ok.sum(0); good = cnt > COVER*(2*h + 1)
        if good.any(): mid = np.nanmedian(q_[:, good], 0); mid = mid - max(0., float(np.nanmedian(mid[-6:]))) if rim else mid; se = 1.4826*np.nanmedian(np.abs(q_[:, good] - mid), 0)*1.25/np.sqrt(cnt[good]/2); M[a, good] = (np.maximum(mid, 0) if rim else mid)*np.clip(1 - (SURE*se/np.maximum(np.abs(mid), 1e-9))**2, 0, 1)
    M = ndi.gaussian_filter1d(ndi.gaussian_filter1d(M, 2.5, axis=0, mode='wrap'), 1., axis=1, mode='nearest'); sm = lambda t: (lambda t: t*t*(3 - 2*t))(np.clip(t, 0, 1)); i_ = int(round(IN/.5)); M[:, :i_] = M[:, i_:i_ + 1]; M = np.clip(M, -MOST, MOST)*sm((DEEP[1] - dd/unit)/(DEEP[1] - DEEP[0])); on = (lit | (~body & (d > -8*unit))) & (d < dd[-1]); g = np.zeros_like(P); g[on] = ndi.map_coordinates(np.concatenate([M, M[:1]]), [az[on]/(2*np.pi)*n3, np.maximum(d[on], 0)/(.5*unit)], order=1, mode='nearest')
    own = gl.bare(u, v, .3*unit/p[2], zone=False) | (~body & ~gl.ringzone(u, v, .02)) | (body & ~lit); fade = np.clip(ndi.distance_transform_edt(own)/(2*unit), 0, 1); top = float(np.abs(g*fade).max()); g = g*np.where(lit, np.minimum(np.maximum(law*head, 1e-9)/(DIM*lev), 1)**-1 if rim else 1., 1.); g = np.minimum(g, 2.); return 1/(1 + g*fade), dict(M=M, dd=dd, fw=q, shift=sh, k=c[nb:], law=law*head, top=top, scatter=sc, d=d, az=np.degrees(az), on=own)
