# Short-span bridge planner

Shorter bridges for 3D prints with closed internal channels, where supports can't be removed.

PrusaSlicer bridges an area with parallel lines in one direction. Over a wide cavity with posts or holes in it, that can leave long lines hanging in open air. This planner runs each line across a short local gap instead, and compares the result with the original and with a simple radial pattern.

![Comparison on the demo part](examples/demo.png)

Demo part, bridge layer at z = 3.20 mm. Lengths count only the part of each line that hangs in the air.

| Pattern | Longest span | Filament in spans over 10 mm |
|---|---|---|
| Original (PrusaSlicer) | 46.8 mm | 92% |
| Radial | 19.0 mm | 76% |
| Shortest path | **13.3 mm** | **19%** |

## Status

**Planning and measurement only.** It does not write printable G-code yet, and the pattern has not been test printed. Some strands end on other strands instead of a wall. That is the biggest open question.

## Install

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Use

Export normal (not binary) G-code from PrusaSlicer, then:

```
python bridge_graph.py part.gcode                 # graph the worst bridge layer
python bridge_graph.py part.gcode --list          # also list every bridge layer
python bridge_graph.py part.gcode --z 9.2         # pick a layer by height
python bridge_graph.py part.gcode --patterns      # original vs radial vs shortest path (add --best-angle for a fourth)
python bridge_graph.py a.gcode b.gcode            # compare slicer settings
```

The graph is saved as `bridge_graph.png` (change it with `--out`). Blue lines are short, red lines are long. The colour scale is 0 to 50 mm unless you set `--max`, so separate graphs can be compared.

To plan from your own outline:

```python
from shapely.geometry import Point
from bridge_planner import plan

cavity = Point(0, 0).buffer(20).difference(Point(0, 0).buffer(5))
strands, kind = plan(cavity, w=0.39)   # rows of x0, y0, x1, y1 in mm, in print order
# kind: 0 = wall to wall, 1 = wall to strand, 2 = strand to strand
```

## How it works

1. Read the walls from the layer below the bridge. What they don't cover is the open cavity.
2. Triangulate the space between the walls (Delaunay). Strips of triangles between two walls give the short local crossings.
3. Lay every fourth crossing first, wall to wall. Then fill in between, stopping a strand where its neighbours already cover the gap.
4. Hatch the small patches left between three walls along their shortest direction.

## Limits

- Length is only a proxy for sag. Cooling, speed, flow and material are not modelled.
- Strands resting on other strands are scored the same as strands resting on walls.
- Tested with PrusaSlicer 2.7.4 G-code. It relies on PrusaSlicer's `;TYPE:`, `;Z:` and `;WIDTH:` comments.
- "Radial" starts from the middle of the cavity's bounding box, so it only suits roughly round parts.

## Tests

```
pip install pytest
python -m pytest
```

They check that strands stay inside the cavity, that every end lands on a wall or an earlier strand, and that no holes are left. `examples/make_demo.py` regenerates the demo STL.

Built with Claude.

## License

MIT, see [LICENSE](LICENSE).
