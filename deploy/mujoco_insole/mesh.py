"""Conforming full insole from the archived PCB polygons, in mm."""

import argparse
import itertools
import json
from pathlib import Path

import gmsh
import numpy as np

ROOT = Path(__file__).resolve().parent


def make_mesh(
    output,
    silicone=7.0,
    films=1,
    film_thickness=0.4,
    h_silicone=5.0,
    h_film=5.0,
    *,
    flat_components=False,
    contact_centres=(),
    generating_only=False,
    refine_contact=False,
):
    thickness = np.atleast_1d(np.asarray(film_thickness, dtype=float))
    if thickness.size == 1 and films in (1, 2):
        thickness = np.repeat(thickness, films)
    if not (
        3 <= silicone <= 7
        and films in (1, 2)
        and thickness.shape == (films,)
        and np.all(np.isfinite(thickness) & (thickness > 0))
        and 0.5 <= h_silicone <= 5
        and 0.5 <= h_film <= 5
    ):
        raise ValueError(
            "Expected silicone 3..7 mm, 1 or 2 films, positive film thickness, mesh 0.5..5 mm"
        )
    geometry = json.loads((ROOT / "geometry.json").read_text())
    outline = geometry["inner_contour"]["xy_mm"]
    parts = [] if flat_components else geometry["components"]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("insole")
        geo = gmsh.model.geo

        def ring(polygon, z):
            coords = np.asarray(polygon)
            if np.linalg.norm(coords[0] - coords[-1]) < 1e-8:
                coords = coords[:-1]
            pts = [geo.addPoint(x, y, z) for x, y in coords]
            lines = [geo.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1])]
            return pts, lines, geo.addCurveLoop(lines)

        def sides(lo, hi):
            up = [geo.addLine(a, b) for a, b in zip(lo[0], hi[0])]
            return [
                geo.addPlaneSurface(
                    [geo.addCurveLoop([a, up[(i + 1) % len(up)], -b, -up[i]])]
                )
                for i, (a, b) in enumerate(zip(lo[1], hi[1]))
            ]

        outer = ring(outline, 0)
        holes, fixed_faces = [], []
        for part in parts:
            bottom = ring(part["footprint_xy_mm"], 0)
            cap = ring(part["footprint_xy_mm"], part["top_z_mm"])
            holes.append(bottom[2])
            fixed_faces.extend(sides(bottom, cap))
            fixed_faces.append(geo.addPlaneSurface([cap[2]]))
        fixed_faces.append(geo.addPlaneSurface([outer[2], *holes]))
        surfaces = list(fixed_faces)
        volumes, caps = [], []
        for level in silicone + np.r_[0.0, np.cumsum(thickness)]:
            upper = ring(outline, level)
            cap = geo.addPlaneSurface([upper[2]])
            walls = sides(outer, upper)
            shell = geo.addSurfaceLoop([*surfaces, *walls, cap])
            volumes.append(geo.addVolume([shell]))
            caps.append(cap)
            outer, surfaces = upper, [cap]
        # A rotationally balanced surface stencil resolves the spherical contact patch
        # without changing the footprint, PCB features, layer heights or material.
        contact_nodes = []
        if len(contact_centres):
            for cx, cy in contact_centres:
                for radius, count in (
                    (0, 1),
                    (1.6, 8),
                    (3.2, 16),
                    (4.8, 24),
                    (6.4, 32),
                ):
                    for angle in 2 * np.pi * np.arange(count) / count:
                        contact_nodes.append(
                            geo.addPoint(
                                cx + radius * np.cos(angle),
                                cy + radius * np.sin(angle),
                                level,
                            )
                        )
        geo.synchronize()
        if contact_nodes:
            gmsh.model.mesh.embed(0, contact_nodes, 2, caps[-1])
        # Nominal edge length of the generating tetrahedra. Respect small CAD features.
        # Smooth the change over one larger target length on either side of a bond.
        shared = min(h_silicone, h_film)
        centres_xy = tuple(map(tuple, contact_centres))
        import math

        def size(dim, tag, x, y, z, lc):
            target = h_silicone if z < silicone else h_film
            if refine_contact and centres_xy:
                distance = math.sqrt(
                    min((x - cx) ** 2 + (y - cy) ** 2 for cx, cy in centres_xy)
                )
                target = min(target, 0.45 * shared + 0.5 * max(0.0, distance - 6.5))
                return target
            if z > silicone:
                return shared + (target - shared) * min(
                    1.0, (z - silicone) / thickness[0]
                )
            return min(target, shared + abs(z - silicone))

        gmsh.model.mesh.setSizeCallback(size)
        for option in (
            "Mesh.MeshSizeFromPoints",
            "Mesh.MeshSizeExtendFromBoundary",
            "Mesh.MeshSizeFromCurvature",
        ):
            gmsh.option.setNumber(option, 0)
        gmsh.model.mesh.generate(3)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        perm = np.argsort(tags)
        tags, xyz = tags[perm], xyz.reshape(-1, 3)[perm]

        def elements(dim, entities, etype, width):
            chunks = []
            for entity in entities:
                types, _, nodes = gmsh.model.mesh.getElements(dim, entity)
                if list(types) != [etype]:
                    raise ValueError(
                        f"Unexpected element type {types} in entity {entity}"
                    )
                chunks.append(np.searchsorted(tags, nodes[0]).reshape(-1, width))
            return np.vstack(chunks).astype(np.int32)

        blocks = [elements(3, [v], 4, 4) for v in volumes]
        skin = [elements(2, [v], 2, 3) for v in caps]
        fixed = elements(2, fixed_faces, 2, 3)
    finally:
        gmsh.finalize()
    cells = np.vstack(blocks)
    material = np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])
    if generating_only:
        volumes_mm3 = [
            float(np.abs(np.linalg.det(xyz[b[:, 1:]] - xyz[b[:, :1]])).sum() / 6)
            for b in blocks
        ]
        area = geometry["inner_contour"]["area_mm2"]
        expected = [
            silicone * area - (0 if flat_components else geometry["rigid_volume_mm3"]),
            *(thickness * area),
        ]
        np.testing.assert_allclose(volumes_mm3, expected, rtol=1e-8)
        for i, face in enumerate(skin[:-1]):
            for block in blocks[i : i + 2]:
                if not np.isin(face, np.unique(block)).all():
                    raise ValueError("Disconnected material interface")
        meta = dict(
            silicone_mm=silicone,
            film_thicknesses_mm=thickness.tolist(),
            h_silicone_mm=h_silicone,
            h_film_mm=h_film,
            surface_area_mm2=area,
            nodes=len(xyz),
            tets=len(cells),
            volume_mm3=volumes_mm3,
            component_count=len(parts),
            contact_centres_mm=np.asarray(contact_centres).tolist(),
        )
        Path(output).parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            output,
            nodes=xyz,
            cells=cells,
            material=material,
            fixed=np.unique(fixed),
            top=skin[-1],
            metadata=json.dumps(meta),
        )
        return meta
    # Barycentric subdivision: four hexahedral parents per generating tet. Each
    # parent contains all six chains vertex -> edge -> face -> tet centroid.
    # The same edge and face IDs are used on both sides of every material bond.
    pairs = list(itertools.combinations(range(4), 2))
    triples = list(itertools.combinations(range(4), 3))

    def subentities(combos, offset):
        ids = np.sort(cells[:, combos], axis=2)
        keys, idx = np.unique(
            ids.reshape(-1, len(combos[0])), axis=0, return_inverse=True
        )
        return (
            xyz[keys].mean(1),
            (offset + idx.reshape(len(cells), -1)).astype(np.int32),
            keys,
        )

    ep, ei, edges = subentities(pairs, len(xyz))
    fp, fi, faces = subentities(triples, len(xyz) + len(ep))
    center_id = np.arange(len(cells), dtype=np.int32) + len(xyz) + len(ep) + len(fp)
    X = np.vstack([xyz, ep, fp, xyz[cells].mean(1)])
    conn = np.empty((len(cells), 24, 4), dtype=np.int32)
    for k, (a, b, c, d) in enumerate(itertools.permutations(range(4))):
        conn[:, k, :] = np.column_stack(
            (
                cells[:, a],
                ei[:, pairs.index(tuple(sorted((a, b))))],
                fi[:, triples.index(tuple(sorted((a, b, c))))],
                center_id,
            )
        )
    conn = conn.reshape(-1, 4)

    # The archived solver uses unsigned reference volumes and signed relative J.
    def lookup(keys, rows):
        form = np.dtype([(f"x{i}", keys.dtype) for i in range(keys.shape[1])])
        return np.searchsorted(
            keys.view(form).ravel(),
            np.ascontiguousarray(np.sort(rows, axis=1)).view(form).ravel(),
        )

    def boundary(tris):
        F = len(xyz) + len(ep) + lookup(faces, tris)
        parts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            E = len(xyz) + lookup(edges, tris[:, [a, b]])
            parts.extend(
                [
                    np.column_stack((tris[:, a], E, F)),
                    np.column_stack((E, tris[:, b], F)),
                ]
            )
        return np.vstack(parts).astype(np.int32)

    top = boundary(skin[-1])
    fixed_nodes = np.unique(boundary(fixed))
    # Independently check actual generating volumes and that the same face is
    # owned by both material volumes, with precisely two incident tetrahedra.
    volumes_mm3 = []
    for b in blocks:
        q = xyz[b]
        volumes_mm3.append(float(abs(np.linalg.det(q[:, 1:] - q[:, :1])).sum() / 6))
    area = geometry["inner_contour"]["area_mm2"]
    expected = [
        silicone * area - (0 if flat_components else geometry["rigid_volume_mm3"])
    ] + (thickness * area).tolist()
    if not np.allclose(volumes_mm3, expected, rtol=1e-8):
        raise ArithmeticError((volumes_mm3, expected))
    for k, tris in enumerate(skin[:-1]):
        bonds = len(xyz) + len(ep) + lookup(faces, tris)
        for group in (k, k + 1):
            if not np.isin(bonds, np.unique(fi[material == group])).all():
                raise ArithmeticError("Disconnected material interface")
    layer_surfaces = {}
    for k in range(len(blocks)):
        group = np.flatnonzero(material == k)
        ids, first, count = np.unique(
            fi[group].ravel(), return_index=True, return_counts=True
        )
        exterior = count == 1
        tris = faces[ids[exterior] - len(xyz) - len(ep)].copy()
        owner = X[center_id[group[first[exterior] // 4]]]
        a, b, c = xyz[tris].transpose(1, 0, 2)
        inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), owner - a) > 0
        tris[inward] = tris[inward, ::-1]
        layer_surfaces[f"surface_{k}"] = boundary(tris)
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(
        silicone_mm=silicone,
        films=films,
        film_mm=float(thickness[0]) if np.all(thickness == thickness[0]) else None,
        film_thicknesses_mm=thickness.tolist(),
        h_silicone_mm=h_silicone,
        h_film_mm=h_film,
        interface_target_mm=shared,
        nodes=len(X),
        tets=len(conn),
        fixed_nodes=len(fixed_nodes),
        component_count=len(parts),
        contact_centres_mm=np.asarray(contact_centres).tolist(),
        volume_mm3=volumes_mm3,
        surface_area_mm2=area,
        interface_triangles=[len(s) * 6 for s in skin[:-1]],
    )
    np.savez_compressed(
        output,
        X=X,
        conn=conn,
        parent_layer=np.repeat(material, 4).astype(np.int8),
        fixed=fixed_nodes,
        top=top,
        outline=np.asarray(outline),
        metadata=json.dumps(report),
        **layer_surfaces,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    for name, default, kind in [
        ("silicone", 7.0, float),
        ("films", 1, int),
        ("h-silicone", 5.0, float),
        ("h-film", 5.0, float),
    ]:
        p.add_argument("--" + name, type=kind, default=default)
    p.add_argument("--film-thickness", nargs="+", type=float, default=[0.4])
    print(json.dumps(make_mesh(**vars(p.parse_args())), indent=2))
