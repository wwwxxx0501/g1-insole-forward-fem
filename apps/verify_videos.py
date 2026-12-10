from pathlib import Path
import os,sys,json,subprocess,argparse
ROOT=Path(__file__).resolve().parents[1]
import imageio_ffmpeg
parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,default=ROOT/'deliverables/final_release/videos');parser.add_argument('--width',type=int,default=1280);parser.add_argument('--height',type=int,default=720);options=parser.parse_args();folder=options.folder;records=[]
for p in sorted(folder.glob('*.mp4')):
 g=imageio_ffmpeg.read_frames(str(p));m=next(g);g.close()
 result=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(p),'-f','null','-'],capture_output=True,text=True,timeout=60)
 ok='h264' in m['codec'] and m['pix_fmt'].startswith('yuv420p') and tuple(m['size'])==(options.width,options.height) and m['fps']==50 and result.returncode==0
 records.append(dict(file=p.name,metadata=m,full_decode_exit=result.returncode,full_decode_errors=result.stderr,pass_codec=ok))
(folder/'codec_validation.json').write_text(json.dumps(records,indent=2))
print('codec_and_decode',sum(r['pass_codec'] for r in records),'/',len(records))
if not all(r['pass_codec'] for r in records):raise SystemExit(2)
