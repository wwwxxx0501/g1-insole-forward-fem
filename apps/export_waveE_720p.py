"""CPU-only QuickTime-compatible copies; no simulation or rendering."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,subprocess,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
import imageio_ffmpeg
B=ROOT/'deliverables/final_release/waveE_fix_20261209/videos';out=B/'720p';out.mkdir(exist_ok=True)
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def convert(p):
 dst=out/p.name;command=[ffmpeg,'-y','-v','error','-i',str(p),'-vf','scale=1280:720','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-r','50','-threads','2','-movflags','+faststart',str(dst)]
 result=subprocess.run(command,capture_output=True,text=True,timeout=120)
 return dict(source=str(p),source_sha256=sha(p),output=str(dst),output_sha256=sha(dst) if dst.exists() else None,command=command,returncode=result.returncode,error=result.stderr,script_sha256=sha(Path(__file__)))
with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(convert,sorted(B.glob('*.mp4'))))
(out/'conversion.json').write_text(json.dumps(records,indent=2))
if len(records)!=14 or any(r['returncode'] for r in records):raise SystemExit('720p conversion incomplete')
print('720p',len(records),flush=True)
