import numpy as np

from exochem.chemistry.species import Adjacency
from exochem.structures import layout, write_structures_pdf

ETHANE = Adjacency.parse("\n".join(["1 C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}", "2 C u0 p0 c0 {1,S} {6,S} {7,S} {8,S}"]
                                   + [f"{i} H u0 p0 c0 {{{1 if i < 6 else 2},S}}" for i in range(3, 9)]))
S4 = Adjacency.parse("\n".join(f"{i} S u0 p2 c0 {{{(i % 4) + 1},S}} {{{(i - 2) % 4 + 1},S}}" for i in range(1, 5)))


def test_ring_layout_is_a_regular_polygon():
    ring = [[1, 3], [0, 2], [1, 3], [2, 0]]
    xy = layout(ring)
    bonds = [np.linalg.norm(xy[i] - xy[j]) for i in range(4) for j in ring[i] if j > i]
    assert np.allclose(bonds, bonds[0], rtol=1e-3)
    assert abs(np.linalg.norm(xy[0] - xy[2]) / bonds[0] - np.sqrt(2)) < 1e-2


def test_pdf_pages_follow_the_grid_size(tmp_path):
    entries = [("C2H6", ETHANE), ("S4", S4)] * 16
    path = write_structures_pdf(entries, tmp_path / "s.pdf", title="t", columns=5, rows=6)
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") >= 2
