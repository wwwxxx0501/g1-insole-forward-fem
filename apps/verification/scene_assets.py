"""Relocate exact repository asset suffixes; never substitute target geometry."""
from pathlib import Path
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[2]
def relocated_scene(path):
 root=ET.parse(path).getroot()
 for node in root.findall('.//asset/*'):
  value=node.get('file')
  if not value:continue
  for marker in ('/scenes/','/tests/assets/','/assets/ycb/'):
   if marker in value:
    candidate=ROOT/(marker[1:]+value.split(marker,1)[1])
    if candidate.is_file():node.set('file',str(candidate));break
 compiler=root.find('compiler')
 if compiler is not None:
  for key in ('meshdir','texturedir'):
   value=compiler.get(key)
   if not value:continue
   for marker in ('/scenes/','/tests/assets/','/assets/ycb/'):
    if marker in value:
     candidate=ROOT/(marker[1:]+value.split(marker,1)[1])
     if candidate.is_dir():compiler.set(key,str(candidate));break
 return ET.tostring(root,encoding='unicode')

