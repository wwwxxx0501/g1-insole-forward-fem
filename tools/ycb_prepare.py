"""Bounded explicit official-YCB download/import. Preparation is NOT grasp certification."""
import argparse,hashlib,json,subprocess,sys,tarfile,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('name',choices=['004_sugar_box','006_mustard_bottle','058_golf_ball','025_mug']);p.add_argument('--download-only',action='store_true');p.add_argument('--reuse-download',action='store_true');a=p.parse_args()
raw=R/'assets/ycb/raw';raw.mkdir(parents=True,exist_ok=True);archive=raw/(a.name+'.tgz')
url=f'https://ycb-benchmarks.s3.amazonaws.com/data/google/{a.name}_google_16k.tgz'
report=dict(url=url,source_kind='official_YCB_google_16k',preparation_is_not_physical_acceptance=True)
start=time.monotonic()
try:
 if not (a.reuse_download and archive.exists()):
  partial=archive.with_suffix('.part')
  # System curl supplies both connection and total wall deadlines.
  subprocess.run(['curl','-fL','--connect-timeout','10','--max-time','300',url,'-o',str(partial)],check=True,timeout=305)
  partial.replace(archive)
 target=raw/('sugar_original.stl' if a.name=='004_sugar_box' else a.name+'.stl')
 with tarfile.open(archive) as tar:
  member=tar.getmember(a.name+'/google_16k/nontextured.stl')
  if member.size>100*1024**2:raise ValueError('mesh member exceeds bounded import size')
  target.write_bytes(tar.extractfile(member).read())
 report['input_sha256']={archive.name:hashlib.sha256(archive.read_bytes()).hexdigest(),target.name:hashlib.sha256(target.read_bytes()).hexdigest()}
 if not a.download_only:
  completed=subprocess.run([sys.executable,str(R/'tools/ycb_import.py'),a.name],cwd=R,timeout=180)
  report['import_returncode']=completed.returncode
  manifest=R/'assets/ycb'/('scan_'+a.name)/'manifest.json'
  if manifest.exists():report['manifest']=str(manifest.relative_to(R));report['manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
except Exception as exc:report['error']=repr(exc)
report['wall_s']=time.monotonic()-start;report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
out=R/'runs/ycb_prepare';out.mkdir(parents=True,exist_ok=True);(out/(a.name+'.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2));sys.exit(0 if not report.get('error') and report.get('import_returncode',0)==0 else 2)

