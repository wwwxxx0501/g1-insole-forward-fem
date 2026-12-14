"""One-shot server-only release packaging. No historical directory is modified."""
import argparse,datetime,hashlib,json,os,shutil,subprocess,tarfile,time
from pathlib import Path
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');p.add_argument('--release-version',choices=['final','v2'],default='final');a=p.parse_args()
version2=a.release_version=='v2'
stage=R.parent/('tactile_delivery_check_20261210/package_v2/tactile_sim' if version2 else 'tactile_delivery_check_20261210/package_final/tactile_sim')
archive=R/('deliverables/tactile_sim_delivery_v2_20261210.tar.gz' if version2 else 'deliverables/tactile_sim_final_delivery_20261210.tar.gz')
receipt_dir=R/('runs/V2/D' if version2 else 'runs/S7');receipt_dir.mkdir(parents=True,exist_ok=True)
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()
dirty=subprocess.check_output(['git','status','--porcelain'],cwd=R,text=True).strip()
plan=dict(source_commit=head,source=str(R),staging=str(stage),archive=str(archive),copy=['git tracked source','toolchain','all current runs (including negative trials)','assets/ycb/raw','videos copied from runs/final_videos'],excludes=['.git','build','cache','deliverables recursion','archive itself'],wall_clock=str(datetime.datetime.now(ZoneInfo('Asia/Shanghai'))))
if a.dry_run:print(json.dumps(plan,indent=2));raise SystemExit(0)
if dirty:raise RuntimeError('Commit verified source/report before final packaging: '+dirty[:2000])
if archive.exists() or stage.exists():raise FileExistsError('Release artifacts already exist; refusing to overwrite')
if not (R/'FINAL_DELIVERY_REPORT.md').exists():raise FileNotFoundError('final report')
started=time.monotonic();stage.mkdir(parents=True)
# git archive contains no build outputs, caches or ignored historical deliverables.
with subprocess.Popen(['git','archive','--format=tar',head],cwd=R,stdout=subprocess.PIPE) as proc:
 with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:tar.extractall(stage,filter='data')
 if proc.wait():raise RuntimeError('git archive failed')
# Tracked legacy deliverables remain in git history, never in this release payload.
if (stage/'deliverables').exists():shutil.rmtree(stage/'deliverables')
shutil.copytree(R/'toolchain',stage/'toolchain',symlinks=True,dirs_exist_ok=True)
shutil.copytree(R/'runs',stage/'runs',symlinks=True,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
raw=R/'assets/ycb/raw'
if raw.exists():shutil.copytree(raw,stage/'assets/ycb/raw',symlinks=True,dirs_exist_ok=True)
videos=R/'runs/final_videos'
if videos.exists():shutil.copytree(videos,stage/'videos',symlinks=True,dirs_exist_ok=True)
(stage/'SOURCE_COMMIT').write_text(head+'\n')
progress=R/'deliverables/final_delivery_20261210/PROGRESS.md'
if progress.exists():shutil.copy2(progress,stage/'PROGRESS.md')
with (stage/'PROGRESS.md').open('a') as f:f.write('\nSOURCE_SEALED '+head+'; final tar checksum/receipt generated externally after archive compression.\n')
# Reject escaping symbolic links; self-contained archives must not reach into old workspaces.
for file in stage.rglob('*'):
 if file.is_symlink():
  target=file.resolve()
  if not target.is_relative_to(stage.resolve()):raise RuntimeError('External symlink in release: '+str(file))
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
files=sorted(p for p in stage.rglob('*') if p.is_file() and p!=stage/'SHA256SUMS' and 'deliverables' not in p.relative_to(stage).parts)
sums=stage/'SHA256SUMS'
sums.write_text(''.join(digest(file)+'  '+str(file.relative_to(stage))+'\n' for file in files))
with (receipt_dir/'final_internal_sha_check.log').open('w') as out:
 subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=stage,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=300)
archive.parent.mkdir(parents=True,exist_ok=True)
partial=archive.with_suffix('.partial')
env=dict(os.environ,GZIP='-1')
# Preserve only checked internal relative links; real payload contents are covered by SHA256SUMS.
subprocess.run(['tar','-czf',str(partial),'-C',str(stage.parent),stage.name],env=env,check=True,timeout=900)
partial.replace(archive);hash_tar=digest(archive)
archive.with_name(archive.name+'.sha256').write_text(hash_tar+'  '+archive.name+'\n')
receipt=dict(**plan,packager_sha256=digest(Path(__file__)),internal_manifest_sha256=digest(sums),archive_sha256=hash_tar,archive_bytes=archive.stat().st_size,internal_sha_files=len(files),internal_sha_check='PASS',wall_s=time.monotonic()-started,finished=str(datetime.datetime.now(ZoneInfo('Asia/Shanghai'))),scope='server-only independent staged hash check; no Mac sync, no Docker/second physical-machine claim')
(receipt_dir/'final_receipt.json').write_text(json.dumps(receipt,indent=2))
archive.with_name(archive.name+'.receipt.json').write_text(json.dumps(receipt,indent=2))
with progress.open('a') as f:f.write('\nDELIVERY_COMPLETE '+str(archive)+' SHA256 '+hash_tar+' source '+head+'\n')
print(json.dumps(receipt,indent=2),flush=True)

