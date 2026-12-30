"""Short-span bridge planner.

plan(void, w) works on any shapely Polygon/MultiPolygon of unsupported area:
 1. Delaunay-triangulate between the walls; strips of triangles give local shortest crossings.
 2. Lay every 4th crossing first (wall to wall), then the rest, stopping a strand where
    converging neighbours already cover it.
 3. Hatch the small leftover patches along their shortest direction.
"""
import numpy as np
from shapely.geometry import Point, LineString
from shapely.ops import unary_union

W = 0.39            # default strand spacing, mm


def edges(poly):
    A, B = [], []
    for g in getattr(poly, 'geoms', [poly]):
        for r in [g.exterior, *g.interiors]:
            c = np.asarray(r.coords); A.append(c[:-1]); B.append(c[1:])
    return np.vstack(A), np.vstack(B)


def chords(P, T, E, chunk=2000):
    """Wall-to-wall chord through each point P along angle T -> (a, b, length)."""
    A, B = E; e = B-A; out = []
    for i in range(0, len(P), chunk):
        p, t = P[i:i+chunk], T[i:i+chunk]
        d = np.c_[np.cos(t), np.sin(t)]
        den = d[:, :1]*e[:, 1]-d[:, 1:]*e[:, 0]
        qx, qy = A[:, 0]-p[:, :1], A[:, 1]-p[:, 1:]
        with np.errstate(all='ignore'):
            s = (qx*e[:, 1]-qy*e[:, 0])/den
            u = (qx*d[:, 1:]-qy*d[:, :1])/den
        ok = (u >= -1e-9) & (u <= 1+1e-9)
        hi = np.where(ok & (s > 0), s, np.inf).min(1)
        lo = np.where(ok & (s <= 0), s, -np.inf).max(1)
        out.append(np.c_[p+d*lo[:, None], p+d*hi[:, None], hi-lo])
    return np.vstack(out)


class Raster:
    def __init__(s, void, h=.1):
        import shapely
        s.h = h; s.x0, s.y0, x1, y1 = void.bounds
        s.nx, s.ny = int((x1-s.x0)/h)+2, int((y1-s.y0)/h)+2
        X, Y = np.meshgrid(s.x0+h*np.arange(s.nx), s.y0+h*np.arange(s.ny))
        s.X, s.Y = X, Y; s.inside = shapely.contains_xy(void, X, Y)
        s.cov = np.zeros(X.shape, bool)

    def strip(s, c, w, n=5):
        a, b = c[:2], c[2:4]; L = np.hypot(*(b-a)); d = (b-a)/L
        t = np.linspace(0, L, max(3, int(L/(s.h*.8))))
        o = (np.arange(n)+.5)/n*w-w/2
        x = a[0]+d[0]*t[:, None]-d[1]*o; y = a[1]+d[1]*t[:, None]+d[0]*o
        return (np.rint((y-s.y0)/s.h).astype(int).clip(0, s.ny-1),
                np.rint((x-s.x0)/s.h).astype(int).clip(0, s.nx-1))


def rings(poly):
    return [np.asarray(r.coords) for r in [poly.exterior, *poly.interiors]]


def strips(poly, step=.12):
    """Delaunay strips between pairs of walls -> ordered lists of chords (a, b)."""
    from scipy.spatial import Delaunay
    import shapely
    P, C = [], []
    for k, r in enumerate(rings(poly)):
        l = LineString(r); m = int(l.length/step)
        P += [l.interpolate(i*l.length/m).coords[0] for i in range(m)]; C += [k]*m
    P, C = np.array(P), np.array(C)
    T = Delaunay(P).simplices; cen = P[T].mean(1)
    T = T[shapely.contains_xy(poly, cen[:, 0], cen[:, 1])]
    tri_edges, owners = {}, {}
    for t, tr in enumerate(T):
        es = [tuple(sorted((tr[i], tr[(i+1) % 3]))) for i in range(3)]
        es = [e for e in es if C[e[0]] != C[e[1]]]
        tri_edges[t] = es
        for e in es: owners.setdefault(e, []).append(t)
    seen, out = set(), []
    def walk(e, t):
        seq = []
        while True:
            es = tri_edges[t]
            if len(es) != 2: break
            e = es[0] if es[1] == e else es[1]
            if e in seen: return seq, True
            seen.add(e); seq.append(e)
            nx = [q for q in owners[e] if q != t]
            if not nx: break
            t = nx[0]
        return seq, False
    for e in owners:
        if e in seen: continue
        seen.add(e); o = owners[e]
        s1, loop = walk(e, o[0])
        s2 = [] if loop or len(o) < 2 else walk(e, o[1])[0]
        seq = s2[::-1]+[e]+s1; ca = C[e[0]]
        out.append((np.array([[*P[p], *P[q]] if C[p] == ca else [*P[q], *P[p]] for p, q in seq]), loop))
    return out


def ruled(chain, loop, E, w, smooth=10.0):
    """Resample a strip to evenly advancing chords, smooth the angle, recast to the walls."""
    c = np.vstack([chain, chain[:1]]) if loop else chain
    if len(c) < 2: return c
    s = np.r_[0, np.cumsum(np.hypot(*(np.diff(c[:, :2], axis=0)).T)+np.hypot(*(np.diff(c[:, 2:], axis=0)).T))]
    h = .1; q = np.arange(0, s[-1], h)
    if len(q) < 3: return c
    D = np.c_[[np.interp(q, s, c[:, k]) for k in range(4)]].T
    m = (D[:, :2]+D[:, 2:])/2; v = D[:, 2:]-D[:, :2]; L0 = np.hypot(*v.T)
    th = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    k = min(int(smooth/h), len(q)//2)
    if k > 2:
        ker = np.hanning(2*k+1); ker /= ker.sum()
        def sm(a, turn=0.):
            pad = np.r_[a[-k:]-turn, a, a[:k]+turn] if loop else np.r_[2*a[0]-a[k:0:-1], a, 2*a[-1]-a[-2:-k-2:-1]]
            return np.convolve(pad, ker, 'valid')
        th = sm(th, 2*np.pi*np.round((th[-1]-th[0])/(2*np.pi))); m = np.c_[sm(m[:, 0]), sm(m[:, 1])]
    K = chords(m, th, E)
    bad = ~np.isfinite(K[:, 4]) | (K[:, 4] > 1.6*L0+1.5); K[bad, :4] = D[bad]
    out = [K[0, :4]]
    for r in K[1:, :4]:
        a, b = out[-1][:2], out[-1][2:]; d = (b-a)/max(np.hypot(*(b-a)), 1e-9)
        far = max(abs(d[0]*(r[1]-a[1])-d[1]*(r[0]-a[0])), abs(d[0]*(r[3]-a[1])-d[1]*(r[2]-a[0])))
        if far >= w: out.append(r)
    return np.array(out)


def plan(void, w=W, clip=.55, min_len=.8):
    """-> strands (n,4), kind: 0 wall-to-wall, 1 wall-to-strand, 2 strand-to-strand (printed in order)."""
    import shapely
    R = Raster(void); S, K = [], []; todo = []
    def lay(c, ends):
        S.append(c); K.append(2-sum(ends)); iy, ix = R.strip(c, w); R.cov[iy, ix] = True
    for poly in getattr(void, 'geoms', [void]):
        E = edges(poly)
        for chain, loop in strips(poly):
            todo.append(ruled(chain, loop, E, w))
    for phase in range(3):                       # every 4th strand first, then halves, then the rest
        for F in todo:
            for i, c in enumerate(F):
                if [i % 4 == 0, i % 4 == 2, i % 2 == 1][phase] is False: continue
                L = np.hypot(*(c[2:]-c[:2]))
                if L < .15: continue
                iy, ix = R.strip(c, w); full = R.cov[iy, ix].mean(1) > clip; n = len(full)
                g = np.flatnonzero(np.diff(np.r_[1, full, 1].astype(int)))
                for i0, i1 in zip(g[::2], g[1::2]):
                    p, q = c[:2]+(c[2:]-c[:2])*i0/(n-1), c[:2]+(c[2:]-c[:2])*min(1, i1/(n-1))
                    ends = (i0 == 0, i1 >= n-1)
                    if any(ends) and (all(ends) or np.hypot(*(q-p)) > min_len): lay(np.r_[p, q], ends)
    # whatever is left (junctions between three walls): hatch each patch along its shortest direction
    wall = void.boundary; far = 3*np.abs(void.bounds).max()
    for _ in range(2):
        cov = unary_union([LineString(c.reshape(2, 2)).buffer(w/2, cap_style=2) for c in S])
        rest = void.difference(cov).buffer(-.13).buffer(.13)
        for g in getattr(rest, 'geoms', [rest]):
            if g.area < .35: continue
            best = None
            for t in np.linspace(0, np.pi, 36, False):
                d = np.array([np.cos(t), np.sin(t)]); nn = np.array([-d[1], d[0]])
                o = np.asarray(g.exterior.coords)@nn; k = max(1, int(np.ceil((np.ptp(o)-.15)/w)))
                pos = o.min()+(np.arange(k)+.5)*np.ptp(o)/k
                ls = [LineString([nn*x-d*far, nn*x+d*far]).intersection(g) for x in pos]
                ls = [y for l in ls for y in getattr(l, 'geoms', [l]) if y.length > .3]
                if not ls: continue
                cost = max(l.length for l in ls)+.02*sum(l.length for l in ls)
                if best is None or cost < best[0]: best = (cost, ls)
            for l in (best[1] if best else []):
                c = np.r_[l.coords[0], l.coords[-1]]
                lay(c, [wall.distance(Point(p)) < .15 for p in (c[:2], c[2:])])
    return np.array(S), np.array(K)


def worst_point_bound(void):
    """Shortest possible wall-to-wall chord through each point of a 1 mm grid."""
    R = Raster(void); iy, ix = np.nonzero(R.inside[::10, ::10]); p = np.c_[R.X[::10, ::10][iy, ix], R.Y[::10, ::10][iy, ix]]
    a = np.arange(48)*np.pi/48
    return np.c_[p, chords(np.repeat(p, 48, 0), np.tile(a, len(p)), edges(void))[:, 4].reshape(-1, 48).min(1)]


def standard(void, w=W, deg=0.):
    """Parallel lines at one angle, like a normal slicer."""
    r = np.abs(void.bounds).max()*1.5
    t = np.deg2rad(deg); d = np.array([np.cos(t), np.sin(t)]); nn = np.array([-d[1], d[0]]); out = []
    for o in np.arange(-r, r, w):
        g = LineString([nn*o-d*2*r, nn*o+d*2*r]).intersection(void)
        out += [np.r_[s.coords[0], s.coords[-1]] for s in getattr(g, 'geoms', [g]) if s.length > .05]
    return np.array(out)


def radial(void, w=W, rmax=None):
    """Rays from the origin, so centre the cavity on (0, 0) first."""
    rmax = rmax or np.abs(void.bounds).max()
    out = []
    for t in np.arange(0, 2*np.pi, w/rmax):
        g = LineString([(0, 0), (3*rmax*np.cos(t), 3*rmax*np.sin(t))]).intersection(void)
        out += [np.r_[s.coords[0], s.coords[-1]] for s in getattr(g, 'geoms', [g]) if s.length > .05]
    return np.array(out)


def stats(S, void, w=W):
    from scipy.ndimage import distance_transform_edt
    L = np.hypot(*(S[:, 2:]-S[:, :2]).T); R = Raster(void)
    for c in S: R.cov[R.strip(c, w*1.15, 7)] = True
    gap = distance_transform_edt(R.inside & ~R.cov)*R.h*2
    j = np.sort(L)[::-1]; cs = np.cumsum(j)
    return dict(n=len(S), max=round(L.max(), 1), typical=round(float(j[np.searchsorted(cs, cs[-1]/2)]), 1),
                over10=round(100*L[L > 10].sum()/L.sum(), 1), over20=round(100*L[L > 20].sum()/L.sum(), 1),
                total_m=round(L.sum()/1000, 2), coverage=round(100*(R.cov & R.inside).sum()/R.inside.sum(), 1),
                max_gap=round(gap.max(), 2), laid_vs_area=round(L.sum()*w/void.area, 2))
