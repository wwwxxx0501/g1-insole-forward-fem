"""Convert an archived franka_description visual mesh set to a millimetre GLB.

Usage: python studio/build_arm.py /path/to/franka_description-main
The original meshes are by Franka Robotics. See FRANKA-LICENSE and FRANKA-NOTICE.
"""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh


def build(source):
    scene=trimesh.Scene()
    for index in range(8):
        tree=ET.parse(source / f'link{index}.dae')
        for element in tree.iter():
            element.tag=element.tag.split('}')[-1]
        geometry={g.get('id'):g for g in tree.findall('.//geometry')}
        colors={m.get('id'): np.fromstring(m.findtext('.//diffuse/color'),sep=' ')
                for m in tree.findall('.//effect')}
        for number,node in enumerate(tree.findall('.//visual_scene/node')):
            transform=np.fromstring(node.findtext('matrix'),sep=' ').reshape(4,4)
            mesh=geometry[node.find('instance_geometry').get('url')[1:]].find('mesh')
            arrays={ar.get('id'):np.fromstring(ar.findtext('float_array'),sep=' ').reshape(-1,3)
                    for ar in mesh.findall('source')}
            tri=mesh.find('triangles')
            ref={v.get('semantic'):v for v in tri.findall('input')}
            polys=np.fromstring(tri.findtext('p'),dtype=int,sep=' ').reshape(-1,len(ref))
            v=arrays[mesh.find('vertices/input').get('source')[1:]]
            n=arrays[ref['NORMAL'].get('source')[1:]]
            unique,inv=np.unique(polys[:,[int(ref[k].get('offset')) for k in ['VERTEX','NORMAL']]],axis=0,return_inverse=True)
            pos=1000*(v[unique[:,0]]@transform[:3,:3].T+transform[:3,3])
            normals=n[unique[:,1]]@np.linalg.inv(transform[:3,:3])
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-12)
            rgb=colors[tri.get('material').replace('-material','-effect')][:3]
            if rgb.min()>.7:rgb=np.array([.81,.85,.9])
            elif rgb.max()<.06:rgb=np.array([.05,.068,.1])
            mat=trimesh.visual.material.PBRMaterial(baseColorFactor=[*rgb,1.],roughnessFactor=.39,metallicFactor=.23)
            piece=trimesh.Trimesh(pos,inv.reshape(-1,3),vertex_normals=normals,process=False,visual=trimesh.visual.TextureVisuals(material=mat))
            name=f'link{index}_{number}'
            scene.add_geometry(piece,node_name=name,geom_name=name)
    Path(__file__).with_name('fr3.glb').write_bytes(scene.export(file_type='glb',include_normals=True))


if __name__=='__main__':
    build(Path(sys.argv[1])/'meshes/robots/fr3/visual')
