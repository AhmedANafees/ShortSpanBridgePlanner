"""Writes demo.stl: a closed round channel with a centre boss and five posts. Slice it with supports off."""
import os, struct
import numpy as np
import shapely
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from shapely.ops import unary_union


def cavity():
    posts = [Point(13*np.cos(t), 13*np.sin(t)).buffer(2.5) for t in np.arange(5)*2*np.pi/5+.3]
    return Point(0, 0).buffer(24, 64).difference(unary_union([Point(0, 0).buffer(5, 32), *posts]))


def extrude(poly, z0, z1):
    tris = []
    for g in getattr(poly, 'geoms', [poly]):
        for t in shapely.constrained_delaunay_triangles(g).geoms:
            c = np.array(orient(t).exterior.coords)[:3]
            tris += [[(*p, z1) for p in c], [(*p, z0) for p in c[::-1]]]
        g = orient(g)
        for r in [g.exterior, *g.interiors]:
            c = np.array(r.coords)
            for p, q in zip(c, c[1:]):
                tris += [[(*p, z0), (*q, z0), (*q, z1)], [(*p, z0), (*q, z1), (*p, z1)]]
    return tris


if __name__ == '__main__':
    disk = Point(0, 0).buffer(27, 64)
    tris = extrude(disk, 0, 1)+extrude(disk.difference(cavity()), 1, 3)+extrude(disk, 3, 4)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo.stl')
    with open(out, 'wb') as f:
        f.write(b'\0'*80+struct.pack('<I', len(tris)))
        for t in tris: f.write(struct.pack('<12fH', 0, 0, 0, *np.ravel(t), 0))
    print('saved', out)
