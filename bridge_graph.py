"""Graph the bridge infill in PrusaSlicer G-code. The longer the unsupported span, the redder the line.

  python bridge_graph.py part.gcode                     one graph, worst bridge layer
  python bridge_graph.py a.gcode b.gcode                compare slicer settings side by side
  python bridge_graph.py part.gcode --patterns          original vs radial vs shortest path
  python bridge_graph.py part.gcode --patterns --best-angle    also add the best single angle
  options: --z 9.2 (pick the layer)  --max 50 (length shown as full red)  --out graph.png  --list
"""
import argparse, os, re, sys
import numpy as np
import shapely
import shapely.affinity
from shapely.ops import unary_union
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

WORD = re.compile(r'([XYZEIJ])(-?\d*\.?\d+)')


def parse(path):
    """-> [{z, seg: (n,4) xy, typ: [n], wid: [n]}] with one entry per layer, extrusions only."""
    if open(path, 'rb').read(4) == b'GCDE':
        sys.exit(f'{path} is binary G-code. In PrusaSlicer turn off "Supports binary G-code" (Printer Settings > General) and export again.')
    layers, cur = [], None
    x = y = e = z = 0.; rel_e = False; rel = False; typ = ''; wid = .45
    for ln in open(path, encoding='utf-8', errors='replace'):
        if ln[0] == ';':
            if ln.startswith(';LAYER_CHANGE'): cur = dict(z=None, seg=[], typ=[], wid=[]); layers.append(cur)
            elif ln.startswith(';Z:') and cur: cur['z'] = float(ln[3:])
            elif ln.startswith(';TYPE:'): typ = ln[6:].strip()
            elif ln.startswith(';WIDTH:'): wid = float(ln[7:])
            continue
        code = ln.split(';')[0].split()
        if not code: continue
        c = code[0]
        if c == 'M83': rel_e = True
        elif c == 'M82': rel_e = False
        elif c == 'G91': rel = rel_e = True
        elif c == 'G90': rel = False
        elif c in ('G0', 'G1', 'G2', 'G3', 'G92'):
            v = {k: float(q) for k, q in WORD.findall(' '.join(code[1:]))}
            if c == 'G92': e = v.get('E', e); x = v.get('X', x); y = v.get('Y', y); continue
            nx = v.get('X', 0 if rel else x)+(x if rel else 0); ny = v.get('Y', 0 if rel else y)+(y if rel else 0)
            de = 0
            if 'E' in v: de = v['E'] if rel_e else v['E']-e; e = v['E'] if not rel_e else e
            if de > 0 and (nx != x or ny != y) and cur is not None:
                pts = [(x, y), (nx, ny)]
                if c in ('G2', 'G3') and 'I' in v:
                    cx, cy = x+v['I'], y+v.get('J', 0); r = np.hypot(x-cx, y-cy)
                    a0, a1 = np.arctan2(y-cy, x-cx), np.arctan2(ny-cy, nx-cx)
                    if c == 'G3' and a1 <= a0: a1 += 2*np.pi
                    if c == 'G2' and a1 >= a0: a1 -= 2*np.pi
                    t = np.linspace(a0, a1, max(3, int(abs(a1-a0)*r/.3))); pts = list(zip(cx+r*np.cos(t), cy+r*np.sin(t)))
                for p, q in zip(pts, pts[1:]):
                    cur['seg'].append((*p, *q)); cur['typ'].append(typ); cur['wid'].append(wid)
            x, y = nx, ny
    if not layers: sys.exit(f'{path}: no ";LAYER_CHANGE" comments, is this PrusaSlicer G-code?')
    return [l for l in layers if l['seg']]


def footprint(l, mask=None):
    s = np.array(l['seg']); w = np.array(l['wid'])
    if mask is not None: s, w = s[mask], w[mask]
    return unary_union(shapely.buffer(shapely.linestrings(s.reshape(-1, 2, 2)), w/2+.01, quad_segs=3))


def bridge_layers(layers):
    """Cut each bridge line where the layer below holds it. Keep the hanging pieces."""
    out = []
    for lo, hi in zip(layers, layers[1:]):
        m = np.char.startswith(np.array(hi['typ'], str), 'Bridge')
        if not m.any(): continue
        s = np.array(hi['seg'])[m]; below = footprint(lo)
        g = shapely.difference(shapely.linestrings(s.reshape(-1, 2, 2)), below)
        g = shapely.get_parts(g); g = g[shapely.length(g) > .05]
        if len(g): out.append(dict(z=hi['z'], s=np.array([np.r_[q.coords[0], q.coords[-1]] for q in g]), below=below, bridge=footprint(hi, m), w=float(np.median(np.array(hi['wid'])[m]))))
    return out


def score(s):
    L = np.hypot(*(s[:, 2:]-s[:, :2]).T); j = np.sort(L)[::-1]; c = np.cumsum(j)
    return L, dict(max=L.max(), half=j[np.searchsorted(c, c[-1]/2)], o10=100*L[L > 10].sum()/L.sum(), o20=100*L[L > 20].sum()/L.sum(), tot=L.sum()/1000)


def patterns(b, best_angle=False):
    """Other patterns over the same cavity, taken from the real walls in the G-code."""
    import bridge_planner as bp
    v = b['bridge'].difference(b['below']).buffer(.25).buffer(-.5).buffer(.25)
    v = shapely.multipolygons([p for p in getattr(v, 'geoms', [v]) if p.area > 5]).buffer(0).simplify(.03)
    if v.is_empty: sys.exit('No open cavity of 5 mm2 or more under this bridge layer.')
    x0, y0, x1, y1 = v.bounds; o = np.array([(x0+x1)/2, (y0+y1)/2]*2); v = shapely.affinity.translate(v, -o[0], -o[1])
    R = np.hypot(x1-x0, y1-y0)/2; pitch = spacing(b)
    out = [('Radial', bp.radial(v, pitch, max(x1-x0, y1-y0)/2)+o), ('Shortest path', bp.plan(v, pitch)[0]+o)]
    if not best_angle: return out
    ang = min(range(0, 180, 10), key=lambda a: score(bp.standard(v, pitch, a))[1]['half'])
    return [(f'Best single angle ({ang}°)', bp.standard(v, pitch, ang)+o), *out]


def spacing(b):
    """Distance between neighbouring parallel bridge lines."""
    s = b['s']; L = np.hypot(*(s[:, 2:]-s[:, :2]).T); d = (s[:, 2:]-s[:, :2])/L[:, None]; a = np.arctan2(d[:, 1], d[:, 0]) % np.pi
    h, e = np.histogram(a, 180, (0, np.pi), weights=L); t = e[h.argmax()]+np.pi/360
    k = np.abs((a-t+np.pi/2) % np.pi-np.pi/2) < .03; t = np.average(a[k], weights=L[k])
    o = np.sort((s[k, :2]+s[k, 2:])@[-np.sin(t), np.cos(t)]/2); q = np.diff(o); q = q[(q > .2) & (q < 1.2)]
    return float(np.median(q)) if len(q) else b['w']


def graph(panels, out, vmax):
    n = len(panels); fig, ax = plt.subplots(2, n, figsize=(6.4*n+.8, 8.6), squeeze=False, height_ratios=[4, 1], layout='constrained')
    sc = [score(p[2]) for p in panels]; top = max(vmax, *(q[1]['max'] for q in sc)); bins = np.arange(0, top+2.5, 2.5); cm = plt.get_cmap('turbo')
    H = [np.histogram(L, bins, weights=100*L/L.sum())[0] for L, _ in sc]; ym = max(h.max() for h in H)*1.15
    for i, ((name, below, s), (L, q)) in enumerate(zip(panels, sc)):
        a = ax[0, i]
        for g in getattr(below, 'geoms', [below]):
            a.add_patch(matplotlib.patches.PathPatch(matplotlib.path.Path.make_compound_path(*[matplotlib.path.Path(np.asarray(r.coords)) for r in [g.exterior, *g.interiors]]), fc='#d4d3ce', ec='none'))
        k = np.argsort(L); lc = LineCollection(s[k].reshape(-1, 2, 2), array=L[k], cmap=cm, clim=(0, vmax), lw=1.1); a.add_collection(lc)
        x0, y0 = s.reshape(-1, 2).min(0)-3; x1, y1 = s.reshape(-1, 2).max(0)+3; a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{name}\nlongest {q['max']:.1f} mm   over 10 mm: {q['o10']:.0f}%   over 20 mm: {q['o20']:.0f}%", fontsize=11)
        h = ax[1, i]; h.bar(bins[:-1]+1.25, H[i], 2.3, color=cm(np.clip((bins[:-1]+1.25)/vmax, 0, 1))); h.set_ylim(0, ym); h.set_xlabel('unsupported length (mm)'); h.spines[['top', 'right']].set_visible(False)
    ax[1, 0].set_ylabel('% of hanging\nfilament'); fig.colorbar(lc, ax=ax[0, :].tolist(), label='unsupported length (mm)', shrink=.8, extend='max')
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"{'pattern':34}{'longest':>9}{'half in >=':>12}{'>10mm':>8}{'>20mm':>8}{'hanging':>10}")
    for (nm, *_), (_, q) in zip(panels, sc): print(f"{nm[:33]:34}{q['max']:7.1f}mm{q['half']:10.1f}mm{q['o10']:7.1f}%{q['o20']:7.1f}%{q['tot']:9.2f}m")
    print('saved', out)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gcode', nargs='+'); ap.add_argument('--z', type=float); ap.add_argument('--max', type=float, default=50)
    ap.add_argument('--out', default='bridge_graph.png'); ap.add_argument('--patterns', action='store_true'); ap.add_argument('--best-angle', action='store_true'); ap.add_argument('--list', action='store_true')
    o = ap.parse_args(); panels = []
    for f in o.gcode:
        B = bridge_layers(parse(f)); nm = os.path.splitext(os.path.basename(f))[0]
        if not B: print(f'{nm}: no unsupported bridge infill'); continue
        if o.list:
            for b in B: q = score(b['s'])[1]; print(f"{nm}  z={b['z']:.2f}  longest {q['max']:.1f} mm  hanging {q['tot']:.2f} m")
        b = min(B, key=lambda b: abs(b['z']-o.z)) if o.z else max(B, key=lambda b: (score(b['s'])[0]**2).sum())
        panels.append((f"{'Original: ' if o.patterns else ''}{nm[:26]}, z={b['z']:.2f}", b['below'], b['s']))
        if o.patterns: panels += [(n, b['below'], s) for n, s in patterns(b, o.best_angle)]
    if panels: graph(panels, o.out, o.max)
