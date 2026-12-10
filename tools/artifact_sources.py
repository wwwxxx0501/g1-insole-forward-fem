"""Final-seal source snapshot index. Do not infer an old producer from today's file hash."""
from pathlib import Path
import subprocess,hashlib,json
R=Path(__file__).resolve().parents[1];out=R/'runs/source_snapshots';out.mkdir(exist_ok=True)
commits=subprocess.check_output(['git','rev-list','442173d..HEAD'],cwd=R,text=True).split()+['442173d']
blobs={};safe=('apps/','adapters/','cpp/','tools/','examples/','tests/','configs/')
for commit in commits:
 for line in subprocess.check_output(['git','ls-tree','-r',commit],cwd=R,text=True).splitlines():
  info,path=line.split('\t',1);mode,kind,oid=info.split()
  if kind!='blob' or not path.startswith(safe) or Path(path).suffix not in ('.py','.cu','.cuh','.cpp','.h','.sh','.json'):continue
  entry=blobs.setdefault(oid,dict(paths=set(),commits=set()));entry['paths'].add(path);entry['commits'].add(commit)
ids=list(blobs);request=''.join(x+'\n' for x in ids).encode()
raw=subprocess.check_output(['git','cat-file','--batch'],cwd=R,input=request);at=0;index={}
for oid in ids:
 end=raw.index(b'\n',at);header=raw[at:end].decode();size=int(header.rsplit(' ',1)[1]);at=end+1;body=raw[at:at+size];at+=size+1
 sha=hashlib.sha256(body).hexdigest();file=out/(sha+'.source');file.write_bytes(body)
 index[sha]=dict(git_blob=oid,paths=sorted(blobs[oid]['paths']),commits=sorted(blobs[oid]['commits']),snapshot=file.name,byte_count=len(body))
# Explicitly recover the short-lived JSON-hygiene-only driver revision used by early T3 trials.
for sha,v in list(index.items()):
 if 'apps/fr3_grasp.py' not in v['paths']:continue
 body=(out/v['snapshot']).read_text(errors='strict')
 if "default=float('inf'))\n       result=dict" in body:
  body=body.replace("default=float('inf'))\n       result=dict","default=None)\n       result=dict").replace('and lifted and held and slip<1.','and lifted and held and slip is not None and slip<1.')
  h=hashlib.sha256(body.encode()).hexdigest()
  if h not in index:
   (out/(h+'.source')).write_text(body);index[h]=dict(paths=['apps/fr3_grasp.py'],commits=[],snapshot=h+'.source',byte_count=len(body.encode()),reconstruction='exact deterministic JSON nonfinite-output correction; identifies content by SHA, not claimed as a committed revision')
(out/'index.json').write_text(json.dumps(dict(scope='content-addressed source revisions available from anchor442173d through release; raw provenance hashes remain authoritative; missing hashes are not silently replaced by current versions',sources=index),indent=2))
print(json.dumps(dict(source_revisions=len(index),commits=len(commits),directory=str(out))))

