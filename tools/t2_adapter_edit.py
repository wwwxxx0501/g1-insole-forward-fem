from pathlib import Path
p=Path('adapters/python/unified.py');s=p.read_text()
s=s.replace("family!='g1' or kind!='plane' or mode!='offline_reference'","family!='g1' or kind not in ('plane','box','heightfield') or mode!='offline_reference'")
s=s.replace('explicit reference meshes are for prescribed G1 plane trajectories','explicit reference meshes are for prescribed G1 analytic terrain trajectories')
s=s.replace("kind not in ('plane','sphere')","kind not in ('plane','sphere','box')")
old="""        geom=model.geom('object_native') if kind=='box' and any(model.geom(i).name=='object_native' for i in range(model.ngeom)) else None
        box_half=(1000*np.asarray(geom.size)).tolist() if geom is not None else [6,2.5,10]"""
new="""        geom=None
        if kind=='box':
            if object_geom is not None:
                if int(np.asarray(object_geom.type).item())!=6:raise ValueError('Box requires explicit mjGEOM_BOX target')
                geom=object_geom
            elif not fr:raise ValueError('G1 Box requires object_geom_name; no implicit dimensions')
            elif any(model.geom(i).name=='object_native' for i in range(model.ngeom)):geom=model.geom('object_native')
        box_half=(1000*np.asarray(geom.size)).tolist() if geom is not None else [6,2.5,10]"""
assert old in s;s=s.replace(old,new)
s=s.replace("if fr or sphere else gpu(np.broadcast_to(base","if fr or sphere or kind=='box' else gpu(np.broadcast_to(base")
p.write_text(s)
p=Path('adapters/mujoco/unified.cu');s=p.read_text().replace('(p.chips==112 && !plane && a->kind!=tactile::Sphere)','(p.chips==112 && !plane && a->kind!=tactile::Sphere && a->kind!=tactile::Box)')
p.write_text(s)

