import os, sys
import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'examples')]
import bridge_graph as bg
import bridge_planner as bp
from make_demo import cavity


@pytest.fixture(scope='module', params=[(0, 0), (125, 105)], ids=['origin', 'mid-bed'])
def case(request):
    void = shapely.affinity.translate(cavity(), *request.param)
    return void, bp.plan(void)[0]


def test_strands_stay_in_cavity(case):
    void, S = case
    assert all(void.buffer(.05).covers(LineString(c.reshape(2, 2))) for c in S)


def test_no_floating_ends(case):
    """Every end touches a wall or a strand printed earlier."""
    void, S = case
    lines = shapely.linestrings(S.reshape(-1, 2, 2))
    for i, c in enumerate(S):
        for p in (Point(c[:2]), Point(c[2:])):
            assert void.boundary.distance(p) <= .1 or shapely.distance(lines[:i], p).min(initial=9) <= bp.W*1.05


def test_no_holes_and_shorter_than_parallel(case):
    void, S = case
    st = bp.stats(S, void)
    assert st['max_gap'] < .4
    best = min(bp.stats(bp.standard(void, deg=a), void)['max'] for a in range(0, 180, 30))
    assert st['max'] < best/2


def test_demo_gcode_spans():
    layers = bg.parse(os.path.join(ROOT, 'examples', 'demo.gcode'))
    b = [b for b in bg.bridge_layers(layers) if abs(b['z']-3.2) < 1e-3]
    assert len(b) == 1
    assert 20 < bg.score(b[0]['s'])[1]['max'] < 48   # cavity is 48 mm across
