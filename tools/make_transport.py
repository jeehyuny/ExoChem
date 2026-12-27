"""Estimate Lennard-Jones transport data with RMG.  Run it in the RMG environment::

    ~/miniforge3/envs/rmg_env/bin/python tools/make_transport.py species_adjacency.txt data/transport.txt

``species_adjacency.txt`` comes from ``exochem export-species <config>``: RMG-format adjacency lists
separated by blank lines, each starting with the species name.  The output has one line per species,
``name  sigma[angstrom]  epsilon[K]  mass[amu]  # source``, read by ``exochem check-collisions``.
Species RMG cannot estimate get sigma = epsilon = 0 and are skipped by the check.
"""
import sys

from rmgpy import settings
from rmgpy.data.rmg import RMGDatabase
from rmgpy.species import Species

KB_J_PER_MOL_K = 8.31446261815324


def main(adj_path, out_path):
    db = RMGDatabase()
    db.load(settings["database.directory"], transport_libraries=["PrimaryTransportLibrary", "GRI-Mech"],
            seed_mechanisms=[], kinetics_families="none", thermo_libraries=[], reaction_libraries=[], depository=False)
    blocks = [b.strip() for b in open(adj_path).read().split("\n\n") if b.strip()]
    lines, bad = ["# name  sigma[A]  epsilon[K]  mass[amu]    (RMG transport estimate)"], []
    for b in blocks:
        name, adj = b.split("\n", 1)
        try:
            spc = Species().from_adjacency_list(adj)
            spc.label = name.strip()
            tr = db.transport.get_transport_properties(spc)[0]
            sigma, eps = tr.sigma.value_si * 1e10, tr.epsilon.value_si / KB_J_PER_MOL_K
            mass = spc.molecule[0].get_molecular_weight() * 1e3
            source = " ".join(str(tr.comment).split())
        except Exception as e:                                  # estimation failed: leave out of the check
            bad.append(f"{name.strip()}: {e}")
            sigma = eps = mass = 0.0
            source = "not estimated"
        lines.append(f"{name.strip():16s} {sigma:10.5f} {eps:10.3f} {mass:10.4f}   # {source}")
    open(out_path, "w").write("\n".join(lines) + "\n")
    print(f"wrote {len(blocks)} species to {out_path}; {len(bad)} could not be estimated")
    for m in bad:
        print("  ", m)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
