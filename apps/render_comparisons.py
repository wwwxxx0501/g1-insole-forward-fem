"""Offline paired replay of the same external load, with fixed/adaptive control."""
from pathlib import Path
import os,sys,json,subprocess
import numpy as np
from PIL import Image,ImageDraw
from render_videos import ROOT,F,imageio_ffmpeg
folder=ROOT/'deliverables/final_release';video=folder/'videos';stage=folder/'waveE';results=[]
for force in (5,10,20):
 names=[f'pull_{mode}_2200_{force}N' for mode in ('fixed','adaptive')]
 states=[json.loads((stage/(n+'.json')).read_text()) for n in names]
 generators=[imageio_ffmpeg.read_frames(str(video/(n+'.mp4')),pix_fmt='rgb24') for n in names]
 metadata=[next(g) for g in generators];dest=video/f'pull_{force}N_fixed_vs_adaptive.mp4'
 encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','50','-i','-','-c:v','libx264','-preset','medium','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
 count=0;first_slip=[s['rows'][0]['relative_mm'][2] for s in states]
 try:
  for frame,buffers in enumerate(zip(*generators)):
   canvas=Image.new('RGB',(1280,720),(15,22,32));d=ImageDraw.Draw(canvas)
   d.text((20,12),f'Wave E | 50 g + {force} N downward pull | same load, fixed vs adaptive',fill='white',font=F(23))
   for j,raw in enumerate(buffers):
    pic=Image.fromarray(np.frombuffer(raw,'uint8').reshape(720,1280,3)).resize((640,360),Image.Resampling.LANCZOS)
    canvas.paste(pic,(j*640,92));d.text((j*640+20,59),('FIXED INITIAL CLAMP' if j==0 else 'TACTILE ADAPTIVE CLAMP'),fill=((95,190,255) if j==0 else (255,170,90)),font=F(19))
   d.text((20,470),'Object downward motion relative to hand [mm] — independently scored, not controller input',fill='white',font=F(17))
   for j,s in enumerate(states):
    row=s['rows'];available=min(frame*20+1,len(row))
    slip=np.array([first_slip[j]-r['relative_mm'][2] for r in row[:available]])
    pts=[(25+1220*k/max(1,len(row)-1),655-np.clip(v,-2,60)*2.2) for k,v in enumerate(slip)]
    if len(pts)>1:d.line(pts,fill=((95,190,255) if j==0 else (255,170,90)),width=3)
    k=min(frame*20,len(row)-1);value=row[k]
    d.text((25+j*640,508),f'clamp {max(abs(np.array(value["wrench"])[:,2])):.2f} N/finger  | pull {abs(value["applied_N"][2]):.1f} N',fill='white',font=F(16))
   dropped=[bool(s.get('action_failures')) for s in states]
   d.text((20,686),f'Actual result: fixed {"DROPPED" if dropped[0] else "not dropped"}; adaptive {"DROPPED" if dropped[1] else "not dropped"} | Offline 1x replay',fill=(255,150,120),font=F(16))
   encoder.stdin.write(np.asarray(canvas).tobytes());count+=1
 finally:
  encoder.stdin.close();code=encoder.wait()
  for g in generators:g.close()
 if code:raise RuntimeError('paired encoder')
 results.append(dict(video=str(dest),frames=count,fps=50,actual_dropped=dropped))
(video/'comparison_metrics.json').write_text(json.dumps(results,indent=2))
print(results)
