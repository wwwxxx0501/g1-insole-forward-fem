"""Chinese full-robot + contact-PIP dashboards, from recorded states only."""
import os
os.environ['MUJOCO_GL']='egl'
from pathlib import Path
import sys,json,argparse,subprocess,math,hashlib
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
from xml.etree import ElementTree as ET
FONT=os.getenv('TACTILE_FONT',str(ROOT/'third_party/fonts/NotoSansCJK-Regular.ttc'))
if not Path(FONT).is_file():raise FileNotFoundError('Chinese font unavailable; restore third_party/fonts or set TACTILE_FONT')
@lru_cache(maxsize=32)
def F(n):return ImageFont.truetype(FONT,n)
def color(t):
 t=float(np.clip(t,0,1))
 return tuple(int(v) for v in ([245,245*(2-2*t),245*(2-2*t)] if t>=.5 else [245*2*t,245*2*t,245]))
def packages(xml):
 for side in ('left','right'):
  for j in range(9):
   site=xml.find(f".//site[@name='{side}_hall_{j}']")
   if site is None:continue
   site.set('rgba','0 0 0 0')
   parent=next(a for a in xml.iter() if site in list(a))
   if parent.find(f"geom[@name='{side}_hall_package_{j}']") is None:
    ET.SubElement(parent,'geom',name=f'{side}_hall_package_{j}',type='box',pos=site.get('pos'),size='.0015 .0015 .0005',rgba='.055 .065 .08 1',contype='0',conaffinity='0',mass='0')
def magnitude_color(t):
 t=float(np.clip(t,0,1))
 stops=[(0.,(241,245,249)),(.3,(254,224,139)),(.65,(244,133,67)),(1.,(180,4,38))]
 for (a,c0),(b,c1) in zip(stops,stops[1:]):
  if t<=b:
   f=(t-a)/(b-a);return tuple(int(round(x*(1-f)+y*f)) for x,y in zip(c0,c1))
 return stops[-1][1]
def force_chart_series(family,wrenches,rotations=None):
 w=np.asarray(wrenches)
 if family=='fr3':
  if rotations is None:raise ValueError('FR3 vertical support needs the recorded pad frames')
  # Published wrenches act ON the pads. Their opposite acts on the held object.
  world=np.einsum('nsij,nsj->nsi',np.asarray(rotations),w[:,:,:3])
  return np.column_stack((abs(w[:,0,2]),abs(w[:,1,2]),-world[:,:,2].sum(1)))
 return np.column_stack((w[:,0,2],w[:,1,2],w[:,:,2].sum(1)))
def nice_step(value):
 if value<=0:return 1.
 exponent=10.**math.floor(math.log10(value))
 return next(x*exponent for x in (1,2,2.5,5,10) if x*exponent>=value)
def dashed(draw,line,fill,width=2,dash=9):
 x0,y0,x1,y1=line;distance=math.hypot(x1-x0,y1-y0)
 for at in np.arange(0,distance,2*dash):
  end=min(distance,at+dash);a=at/max(distance,1e-30);b=end/max(distance,1e-30)
  draw.line((x0+(x1-x0)*a,y0+(y1-y0)*a,x0+(x1-x0)*b,y0+(y1-y0)*b),fill=fill,width=width)
def dashed_polyline(draw,points,fill,width=3,on=9.,off=6.):
 phase=0.
 for (x0,y0),(x1,y1) in zip(points,points[1:]):
  length=math.hypot(x1-x0,y1-y0);at=0.
  while at<length:
   period=on+off;current=phase%period;visible=current<on
   run=min(length-at,(on-current) if visible else (period-current))
   if run<=1.e-9:phase+=1.e-7;continue
   if visible:
    a=at/length;b=(at+run)/length
    draw.line((x0+(x1-x0)*a,y0+(y1-y0)*a,x0+(x1-x0)*b,y0+(y1-y0)*b),fill=fill,width=width)
   at+=run;phase+=run
def force_chart(draw,times,series,i,weight,family,hall_feedback=False):
 colors=[(72,205,232),(255,175,85),(121,231,150)]
 labels=['左指夹紧力','右指夹紧力（虚线）','双指竖向承重'] if family=='fr3' else ['左脚垂向力','右脚垂向力（虚线）','双脚总支撑力']
 if hall_feedback:labels=['左指 Fn 真值','霍尔估计 Fn（虚线）','控制目标夹力']
 draw.rectangle((0,790,1120,1080),fill=(16,24,35))
 draw.text((20,800),'受力随时间变化',font=F(24),fill='white')
 for j,label in enumerate(labels):
  x=24+j*255
  if j==1:dashed(draw,(x,848,x+25,848),colors[j],width=4,dash=6)
  else:draw.line((x,848,x+25,848),fill=colors[j],width=4)
  draw.text((x+32,835),label,font=F(19),fill=colors[j])
 dashed(draw,(808,848,833,848),(215,221,232))
 draw.text((841,835),('重力' if family=='fr3' else '体重')+f' {weight:.2f} N',font=F(19),fill=(215,221,232))
 x0,y0,x1,y1=120,883,1092,1025
 lo=min(0.,float(np.min(series)));hi=max(weight,float(np.max(series)),.01);step=nice_step((hi-lo)/5.)
 low=math.floor(lo/step)*step;high=math.ceil(hi/step)*step
 if high<=low:high=low+step
 def py(v):return y1-(v-low)*(y1-y0)/(high-low)
 draw.multiline_text((20,933),'力\n(N)',font=F(19),fill=(220,230,240),spacing=2)
 for v in np.arange(low,high+.5*step,step):
  y=py(v);draw.line((x0,y,x1,y),fill=(48,64,82))
  label=f'{v:.0f}' if step>=1 else f'{v:.2f}'.rstrip('0').rstrip('.')
  box=draw.textbbox((0,0),label,font=F(17));draw.text((x0-10-(box[2]-box[0]),y-11),label,font=F(17),fill=(205,220,235))
 end=max(.001,float(times[-1]));time_step=nice_step(end/5.);ticks=list(np.arange(0,end+1e-9,time_step))
 if not ticks or abs(ticks[-1]-end)>.35*time_step:ticks.append(end)
 for t in ticks:
  x=x0+t/end*(x1-x0);draw.line((x,y0,x,y1),fill=(48,64,82))
  label=f'{t:.2f}'.rstrip('0').rstrip('.') if t else '0';box=draw.textbbox((0,0),label,font=F(17))
  draw.text((min(x1-(box[2]-box[0]),max(x0,x-(box[2]-box[0])/2)),1030),label,font=F(17),fill=(205,220,235))
 draw.rectangle((x0,y0,x1,y1),outline=(110,132,153));dashed(draw,(x0,py(weight),x1,py(weight)),(215,221,232),width=2)
 for j in range(3):
  points=[(x0+float(t)/end*(x1-x0),py(v)) for t,v in zip(times[:i+1],series[:i+1,j])]
  if len(points)>1:
   if j==1:dashed_polyline(draw,points,colors[j])
   else:draw.line(points,fill=colors[j],width=3)
  if points:
   x,y=points[-1];draw.ellipse((x-3,y-3,x+3,y+3),fill=colors[j])
 draw.text((505,1051),'仿真时间 (s)',font=F(18),fill=(220,230,240))
def palette_color(name,t):
 return tuple(int(v) for v in palette_table(name)[int(255*np.clip(t,0,1))])
@lru_cache(maxsize=4)
def palette_table(name):
 from matplotlib import colormaps
 return (colormaps[name](np.linspace(0,1,256))[:,:3]*255).astype('uint8')
def material_uv(xy,family):
 xy=np.asarray(xy)
 return np.column_stack((xy[:,1],xy[:,0])) if family=='g1' else xy.copy()
class SurfaceRaster:
 def __init__(self,xy,faces,family,width,height):
  import matplotlib.tri as mtri
  self.family=family;self.xy=np.asarray(xy);self.faces=faces;self.width=width;self.height=height
  uv=material_uv(xy,family);self.uv=uv;self.low=uv.min(0);self.span=np.maximum(np.ptp(uv,axis=0),1e-12)
  self.scale=min((width-8)/self.span[0],(height-8)/self.span[1]);self.offset=(np.array([width,height])-self.scale*self.span)/2
  yy,xx=np.indices((height,width));points=np.column_stack(((xx.ravel()-self.offset[0])/self.scale+self.low[0],(height-yy.ravel()-self.offset[1])/self.scale+self.low[1]))
  triangulation=mtri.Triangulation(uv[:,0],uv[:,1],faces)
  tid=triangulation.get_trifinder()(points[:,0],points[:,1]);self.mask=tid>=0
  self.ids=faces[tid[self.mask]]
  a=uv[self.ids];matrix=np.stack((a[:,0]-a[:,2],a[:,1]-a[:,2]),axis=2)
  ab=np.linalg.solve(matrix,(points[self.mask]-a[:,2])[:,:,None])[:,:,0]
  self.bary=np.column_stack((ab,1-ab.sum(1)))
 def pixel(self,xy):
  uv=material_uv(np.asarray(xy).reshape(1,2),self.family)[0]
  p=(uv-self.low)*self.scale+self.offset
  return p[0],self.height-p[1]
 def draw(self,canvas,skin,frame,side,limit,position):
  faces=self.faces;world=skin['skin_nodes_world_m'][frame,side].astype(float)
  r=self.xy[faces];area=.5*np.abs((r[:,1,0]-r[:,0,0])*(r[:,2,1]-r[:,0,1])-(r[:,1,1]-r[:,0,1])*(r[:,2,0]-r[:,0,0]))*1e-6
  pressure=skin['skin_pressure_kPa'][frame,side].astype(float);load=pressure*area*1000
  numerator=np.zeros(len(self.xy));denominator=np.zeros(len(self.xy))
  np.add.at(numerator,faces.ravel(),np.repeat(load/3,3));np.add.at(denominator,faces.ravel(),np.repeat(area/3,3))
  node_pressure=numerator/np.maximum(1000*denominator,1e-30)
  pixels=np.einsum('ij,ij->i',node_pressure[self.ids],self.bary)
  rgb=np.empty((self.height,self.width,3),'uint8');rgb[:]=[235,242,244]
  rgb.reshape(-1,3)[self.mask]=palette_table('inferno')[np.rint(255*np.sqrt(np.clip(pixels/limit,0,1))).astype(int)]
  image=Image.fromarray(rgb);d=ImageDraw.Draw(image)
  if load.sum()>1e-10:
   center=np.average(self.xy[faces].mean(1),axis=0,weights=load);x,y=self.pixel(center)
   d.ellipse((x-6,y-6,x+6,y+6),fill=(250,250,250),outline=(10,20,25),width=2)
   d.line((x-4,y,x+4,y),fill=(10,20,25),width=1);d.line((x,y-4,x,y+4),fill=(10,20,25),width=1)
  canvas.paste(image,position)
def skin_panel(canvas,draw,skin,frame,limit,family,raster,normal):
 draw.rectangle((1120,310,1920,680),fill=(235,242,244))
 title='指垫接触压载' if family=='fr3' else '足底压力'
 draw.text((1140,325),title,font=F(29),fill=(10,28,35))
 draw.text((1410,332),'压力中心 ○',font=F(18),fill=(75,90,95))
 for k in range(240):draw.line((1645+k,328,1645+k,339),fill=tuple(palette_table('inferno')[k*255//239]))
 draw.text((1645,345),'0',font=F(16),fill=(35,50,55));draw.text((1740,345),f'{limit:.1f} kPa',font=F(16),fill=(35,50,55))
 draw.text((1750,366),'√ 映射',font=F(16),fill=(65,80,85))
 if skin is None:
  draw.text((1190,460),'本段未记录空间接触场，不推算压力',font=F(24),fill=(130,60,45));return
 for side in range(2):
  x=1160+385*side;label=('左指' if side==0 else '右指') if family=='fr3' else ('左脚' if side==0 else '右脚')
  draw.text((x,382),label,font=F(23),fill=(10,28,35))
  draw.text((x+100,374),('夹紧' if family=='fr3' else '支撑')+f' {normal[side]:.1f} N',font=F(21),fill=(35,50,55))
  peak=float(skin['skin_pressure_kPa'][frame,side].max())
  draw.text((x+100,400),f'峰值 {peak:.1f} kPa',font=F(17),fill=(65,80,85))
  if skin['skin_valid'][frame,side]:
   at=(x+60,428) if family=='fr3' else (x,430)
   raster.draw(canvas,skin,frame,side,limit,at)
  else:draw.text((x,460),'载荷闭合未通过',font=F(22),fill=(160,45,45))
 draw.text((1140,653),'法向接触载荷 / 初始面积；固定P99色标，超量程同色',font=F(17),fill=(65,80,85))
def hall_panel(draw,values,limit,family,chips,outline=None,hall_feedback=False):
 draw.text((1140,690),'Hall 磁场变化 |ΔB|',font=F(29),fill='white')
 draw.text((1140,727),('已扣除当前开度空载场 B_empty(jaw)' if hall_feedback else '相对首帧；统一固定色标，超量程同色'),font=F(17),fill=(190,210,225))
 for side in range(2):
  x0=1160+385*side;count=9 if family=='fr3' else 112;v=values[count*side:count*(side+1)]
  label=('左指' if side==0 else '右指') if family=='fr3' else ('左脚' if side==0 else '右脚')
  draw.text((x0,755),label+f'  峰值 {max(v):.1f} μT',font=F(20),fill=(100,210,230) if side==0 else (255,184,102))
  if family=='fr3':
   size=250;xx=x0+40;top=788;scale=size/20.
   draw.rectangle((xx,top,xx+size,top+size),fill=(24,38,50),outline=(80,105,125))
   for chip,(cx,cy) in enumerate(chips):
    x=xx+(cx+10)*scale;y=top+(10-cy)*scale;half=1.5*scale;value=float(v[chip]);shade=palette_color('viridis',value/limit)
    draw.rectangle((round(x-half),round(y-half),round(x+half),round(y+half)),fill=shade,outline=(90,112,130))
    text=f'{value:.1f}';font=F(14 if len(text)<=5 else 12);box=draw.textbbox((0,0),text,font=font)
    draw.text((x-(box[2]-box[0])/2,y-10),text,font=font,fill=(12,22,30) if sum(shade)>400 else (248,250,252))
   draw.text((xx+6,top+size-20),'20×20 mm；芯片3 mm / 间隙3 mm',font=F(12),fill=(190,208,220))
  else:
   X,boundary,low,span=outline;uv=material_uv(X[:,:2],family);uvlow=uv.min(0);uvspan=np.ptp(uv,axis=0);scale=min(330/uvspan[0],155/uvspan[1]);off=(np.array([340,165])-uvspan*scale)/2
   top=806
   for a,b in boundary:
    xy=(uv[[a,b]]-uvlow)*scale+off;draw.line((x0+xy[0,0],top+165-xy[0,1],x0+xy[1,0],top+165-xy[1,1]),fill=(80,110,130),width=2)
   for chip,xy in enumerate(material_uv(chips,family)):
    x,y=(xy-uvlow)*scale+off;x+=x0;y=top+165-y
    draw.ellipse((x-4.5,y-4.5,x+4.5,y+4.5),fill=palette_color('viridis',float(v[chip])/limit),outline=(50,76,90))
   draw.text((x0+80,980),'脚跟 → 前掌',font=F(18),fill=(165,192,210))
 # Shared Hall scale below the panels.
 y=1046 if family=='fr3' else 1014;xx=1220;width=610
 for k in range(width):draw.line((xx+k,y,xx+k,y+9),fill=palette_color('viridis',k/(width-1)))
 for fraction in (0,.5,1.):
  label=f'{limit*fraction:.1f}';box=draw.textbbox((0,0),label,font=F(14));draw.text((xx+fraction*width-(box[2]-box[0])/2,y+11),label,font=F(14),fill=(195,215,230))
 draw.text((1140,y+10),'μT',font=F(16),fill=(195,215,230))
def decorate_contact_skin(scene,skin,frame,limit):
 if skin is None:return
 faces=skin['skin_triangles']
 for side in range(2):
  if not skin['skin_valid'][frame,side]:continue
  points=skin['skin_nodes_world_m'][frame,side].astype(float)
  pressure=skin['skin_pressure_kPa'][frame,side]
  for face in np.flatnonzero(pressure>1.e-5):
   if scene.ngeom>=scene.maxgeom:raise RuntimeError('contact surface exceeds rendering capacity')
   a,b,c=points[faces[face]];e1=b-a;e2=c-a;l1=np.linalg.norm(e1);l2=np.linalg.norm(e2)
   normal=np.cross(e1,e2);normal/=max(np.linalg.norm(normal),1e-30)
   # MuJoCo decorative triangles have vertices (0,0), (size.x,0), (0,size.y).
   # The rendering transform below maps those exactly onto the FEM face.
   matrix=np.column_stack((e1/max(l1,1e-30),e2/max(l2,1e-30),normal))
   rgb=palette_color('inferno',np.sqrt(np.clip(float(pressure[face])/limit,0,1)))
   geom=scene.geoms[scene.ngeom]
   mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_TRIANGLE,np.array([l1,l2,1.]),a,matrix.ravel(),np.r_[.58*np.array(rgb)/255.,.97])
   geom.category=mj.mjtCatBit.mjCAT_DECOR;geom.emission=.1;geom.specular=0.
   scene.ngeom+=1
def contact_legend(draw,skin,frame,limit):
 draw.rectangle((630,974,1090,1048),fill=(16,24,35))
 if skin is None:
  draw.text((642,984),'未记录接触场：不推算压力',font=F(20),fill=(245,190,120));return
 if not np.all(skin['skin_valid'][frame]):
  draw.text((642,984),'本帧接触场未过载荷闭合核验',font=F(18),fill=(245,170,120));return
 peak=float(skin['skin_pressure_kPa'][frame].max())
 draw.text((642,977),f'面均法向接触压载  峰值 {peak:.1f} kPa',font=F(18),fill='white')
 for x in range(330):draw.line((645+x,1007,645+x,1018),fill=magnitude_color(x/329.))
 draw.text((642,1021),'0',font=F(15),fill='white')
 label=f'{limit:.1f} kPa';draw.text((1030-draw.textlength(label,font=F(15)),1021),label,font=F(15),fill='white')
def render(path,out):
 with np.load(path,allow_pickle=False) as z:
  skin={key:z[key] for key in ('skin_nodes_world_m','skin_pressure_kPa','skin_valid','skin_triangles','skin_force_closure_N','skin_face_force_world_N')} if 'skin_nodes_world_m' in z.files else None
  if skin is not None:
   skin['skin_valid'] &= np.isfinite(skin['skin_force_closure_N']) & (skin['skin_force_closure_N']<=1e-9)
   if 'skin_reference_xy_mm' in z.files:skin['reference_xy_mm']=z['skin_reference_xy_mm']
  q=z['qpos'];times=z['time_s'];W=z['wrench'];B=z['Hall_uT'];family=str(z['family']);scene=Path(str(z['scene_xml']));complete=bool(z['complete']);hud=json.loads(str(z['hud_json']));steps=z['step']
 if not len(q):return dict(source=str(path),status='NO_SAVED_FRAME')
 stem=path.stem.replace('_video_traj','');raw=path.with_name(stem+'.json')
 record=json.loads(raw.read_text()) if raw.exists() else {};rows=record.get('rows',[])
 if not scene.exists():scene=path.with_name(stem+'.xml')
 audited=[v.get('cpu_pass',v.get('online_pass')) for row in rows for v in row.get('independent_cpu',[]) if isinstance(v,dict)]
 cpu_failed=any(v is False for v in audited)
 source_commit=record.get('provenance',{}).get('git_commit',record.get('git_commit','unrecorded'))
 render_meta=path.with_name(stem+'.render_meta.json')
 if render_meta.exists():source_commit=json.loads(render_meta.read_text())['git_commit']
 title={'hold150':'150 g 悬空稳抓','hold500':'500 g 悬空稳抓','pull_fixed':'固定夹力外拉对照','pull_adaptive':'触觉自适应防滑','usb_insert':'0.2 mm 方孔插入','usb_align':'方孔对位','harness':'原生球铰线束抓持','cylinder':'自由圆柱搬运','sphere':'自由球体受扰','walk':'G1 真实行走'}.get(record.get('task',record.get('scenario','harness' if 'harness' in stem else '')),stem)
 if record.get('task_score',{}).get('task','').startswith('original STL'):title='原始 STL 圆柱：自由抓取稳持'
 if record.get('object_manifest'):
  vm=record['object_manifest'];title=vm['name']+(' 合成等效件（非原始扫描）' if vm.get('source_kind')=='synthetic_equivalent' else ' 官方扫描 STL')
 if record.get('scenario')=='wind':title='线缆部分绕行后安全停手（非 STL）' if record.get('wind_jam') else '胶囊线缆绕柱（非 STL）'
 if family=='g1':title='G1 ONNX 闭环仿真（候选网）' if record.get('mesh_identity','').startswith('diagfix') else 'G1 ONNX 闭环仿真'
 xml=ET.parse(scene).getroot()
 compiler=xml.find('compiler')
 if compiler is not None:
  for key in ('meshdir','texturedir'):
   value=compiler.get(key)
   if value and Path(value).is_absolute() and not Path(value).exists() and '/scenes/' in value:
    compiler.set(key,str(ROOT/'scenes'/value.split('/scenes/',1)[1]))
 # Relocate only the exact repository-relative asset suffix; never substitute geometry.
 for asset_node in xml.findall('.//asset/*'):
  file=asset_node.get('file')
  if file and Path(file).is_absolute() and not Path(file).exists():
   for marker in ('/scenes/','/tests/assets/','/assets/ycb/'):
    if marker in file:
     candidate=ROOT/marker.strip('/')/file.split(marker,1)[1]
     if candidate.exists():asset_node.set('file',str(candidate));break
 for a in list(xml.findall('extension')):xml.remove(a)
 for s in xml.findall('sensor'):
  for a in list(s):
   if a.tag=='plugin':s.remove(a)
 packages(xml)
 asset=xml.find('asset')
 if asset is None:asset=ET.SubElement(xml,'asset')
 ET.SubElement(asset,'texture',name='replay_sky',type='skybox',builtin='gradient',rgb1='.73 .82 .88',rgb2='.91 .94 .96',width='512',height='512')
 ET.SubElement(asset,'texture',name='replay_floor_tex',type='2d',builtin='checker',rgb1='.24 .30 .34',rgb2='.33 .39 .43',width='512',height='512')
 ET.SubElement(asset,'material',name='replay_floor',texture='replay_floor_tex',texrepeat='6 6',reflectance='.05')
 for g in xml.findall('.//geom'):
  if g.get('type')=='plane':g.set('material','replay_floor')
 visual=xml.find('visual')
 if visual is None:visual=ET.SubElement(xml,'visual')
 h=visual.find('headlight')
 if h is None:h=ET.SubElement(visual,'headlight')
 h.set('ambient','.8 .8 .8');h.set('diffuse','.9 .9 .9')
 m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mj.MjData(m)
 assert m.nq==q.shape[1]
 m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080
 for k in range(m.ngeom):
  name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,k) or ''
  if name in ('object_native','object_visual','second_object') or name.startswith('segment_'):m.geom_rgba[k]=[.95,.34,.075,1.]
 renderer=mj.Renderer(m,height=700,width=1120,max_geom=30000)
 close_renderer=mj.Renderer(m,height=300,width=400,max_geom=30000)
 main=mj.MjvCamera();close=mj.MjvCamera()
 for c in (main,close):mj.mjv_defaultCamera(c)
 main.azimuth=135;main.elevation=-20;close.azimuth=55;close.elevation=-10;close.distance=.11
 chips=np.load(ROOT/'profiles/g1/chips.npy')[:,:2] if family=='g1' else np.array([[x,y] for y in (-6,0,6) for x in (-6,0,6)])
 if family=='g1':
  with np.load(ROOT/'profiles/g1/compact_Z4B.npz') as mesh:
   X=mesh['nodes'];faces=mesh['top']
  edge,count=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0,return_counts=True)
  boundary=edge[count==1];low=X[:,:2].min(0);span=np.maximum(np.ptp(X[:,:2],axis=0),1e-6)
 delta=B-B[0];magnitude=np.linalg.norm(delta,axis=2);hall_limit=max(.1,float(np.percentile(magnitude,95)))
 if family=='fr3':
  sites=[m.site(side+'_face').id for side in ('left','right')];rotations=[]
  for configuration in q:
   d.qpos[:]=configuration;mj.mj_kinematics(m,d);rotations.append(d.site_xmat[sites].reshape(2,3,3).copy())
  series=force_chart_series(family,W,rotations)
  try:mass=float(m.body_mass[m.geom_bodyid[m.geom('object_visual' if record.get('object_manifest') else 'object_native').id]])
  except KeyError:mass=float(sum(m.body_mass[j] for j in range(m.nbody) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,j) or '').startswith('link_')))
 else:
  series=force_chart_series(family,W);mass=float(m.body_mass.sum())
 hall_feedback=record.get('controller')=='Hall_18 and jaw encoders'
 if hall_feedback:
  title='纯霍尔闭环抓取' if stem.endswith('adaptive') else '固定夹持目标对照'
  # Control consumes the previous sample. Compare Fn at the sensor timestamp.
  samples=[rows[int(k)].get('hall_observation') for k in steps]
  delta=np.stack([v['delta_B_uT'] if v else np.zeros((18,3)) for v in samples])
  magnitude=np.linalg.norm(delta,axis=2);hall_limit=max(.1,float(np.percentile(magnitude,95)))
  series=np.array([[abs(rows[max(0,int(k)-1)]['wrench'][0][2]),v['Fn_hat_N'][0] if v else 0.,rows[int(k)]['setpoint_N']] for k,v in zip(steps,samples)])
 weight=mass*9.81
 np.savez_compressed(out/(stem+'_plot_data.npz'),time_s=times,force_N=series,hall_delta_magnitude_uT=magnitude,weight_N=weight)
 movie=out/(stem+'_'+str(source_commit)[:7]+'.mp4')
 process=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','50','-i','-','-an','-c:v','libx264','-preset','medium','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
 poster=None;end_hold_frames=0
 positive_pressure=skin['skin_pressure_kPa'][skin['skin_pressure_kPa']>1e-4] if skin is not None else np.array([])
 pressure_limit=max(1.,float(np.percentile(positive_pressure,99))) if len(positive_pressure) else 1.
 raster=None
 if skin is not None:
  if 'reference_xy_mm' not in skin:
   ref=np.load(ROOT/'profiles'/('fr3/h1.4_z4f1.npz' if family=='fr3' else 'g1/compact_Z4B.npz'))
   if family=='fr3':
    Xref=ref['xyz_mm'];topids=np.flatnonzero(Xref[:,2]==7.4)
   else:Xref=ref['nodes'];topids=np.unique(ref['top'])
   skin['reference_xy_mm']=Xref[topids,:2]
  xy=skin['reference_xy_mm'];triangles=skin['skin_triangles'];rr=xy[triangles]
  ref_area_mm2=.5*np.abs((rr[:,1,0]-rr[:,0,0])*(rr[:,2,1]-rr[:,0,1])-(rr[:,1,1]-rr[:,0,1])*(rr[:,2,0]-rr[:,0,0]))
  if family=='g1':
   normal_load=np.maximum(0.,skin['skin_face_force_world_N'][:,:,:,2])
  else:
   # The recorded rigid pose supplies the pad reference normal; the full
   # force vectors are original, unmodified FEM output.
   ref_normals=np.asarray(rotations)[:,:,:,2]
   normal_load=np.maximum(0.,-np.einsum('nsfi,nsi->nsf',skin['skin_face_force_world_N'],ref_normals))
  skin['skin_pressure_kPa']=normal_load/np.maximum(ref_area_mm2,1e-30)[None,None,:]*1000.
  positive=skin['skin_pressure_kPa'][skin['skin_pressure_kPa']>1e-4]
  pressure_limit=max(1.,float(np.percentile(positive,99))) if len(positive) else 1.
  np.savez_compressed(out/(stem+'_skin_load.npz'),time_s=times,normal_load_N=normal_load,reference_face_area_mm2=ref_area_mm2,reference_pressure_kPa=skin['skin_pressure_kPa'],
      definition='FEM contact-normal resultant / undeformed skin face area; G1 uses exact world-Z; FR3 uses pad normal from saved rigid kinematics. Visualization only; original fields untouched.')
  raster=SurfaceRaster(xy,triangles,family,220 if family=='fr3' else 340,220 if family=='fr3' else 165)
 transparent=set()
 if family=='fr3':
  transparent={g for g in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or '').startswith(('segment_','object_native','object_visual','second_object'))}
  finger_bodies={m.body('fr3_'+side+'finger').id for side in ('left','right')}
  for g in range(m.ngeom):
   body=int(m.geom_bodyid[g]);name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or ''
   while body and body not in finger_bodies:body=int(m.body_parentid[body])
   if body in finger_bodies and 'hall_package' not in name:transparent.add(g)
 else:
  feet={m.body(side+'_ankle_roll_link').id for side in ('left','right')}
  for g in range(m.ngeom):
   body=int(m.geom_bodyid[g])
   while body and body not in feet:body=int(m.body_parentid[body])
   if body in feet or (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or '')=='ground':transparent.add(g)
 def view(camera,closeup=False):
  engine=close_renderer if closeup else renderer
  engine.update_scene(d,camera)
  if skin is not None:
   for j in range(engine.scene.ngeom):
    geom=engine.scene.geoms[j]
    if geom.objtype==mj.mjtObj.mjOBJ_GEOM and geom.objid>=0:
     name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,geom.objid) or ''
     if name.endswith(('_silicone','_film')):geom.rgba[3]=.06 if closeup else .18
     if closeup and (geom.objid in transparent or name.endswith('_pcb')):geom.rgba[3]=.18
   if closeup:decorate_contact_skin(engine.scene,skin,i,pressure_limit)
  return Image.fromarray(engine.render())
 try:
  for i,configuration in enumerate(q):
   d.qpos[:]=configuration;mj.mj_forward(m,d)
   if family=='fr3':
    sites=[m.site(s+'_face').id for s in ('left','right')]
    ids=[j for j in range(m.nbody) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,j) or '').startswith('fr3_')]
    body=d.xpos[ids];main.lookat[:]=(body.min(0)+body.max(0))*.5;main.distance=max(1.0,1.35*np.linalg.norm(np.ptp(body,axis=0)))
    close.lookat[:]=d.site_xpos[sites].mean(0)
    payload_name=next((name for name in ('object_visual','object_native') if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,name)>=0),None)
    if payload_name:mass=float(m.body_mass[m.geom_bodyid[m.geom(payload_name).id]])
    else:mass=float(sum(m.body_mass[j] for j in range(m.nbody) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,j) or '').startswith('link_')))
    mass_label=f'物体 {mass*1000:.0f} g / {mass*9.81:.2f} N'
   else:
    feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')];center=d.xpos[feet].mean(0)
    main.lookat[:]=center+[0,0,.65];main.distance=2.1;close.lookat[:]=center+[0,0,.08];close.distance=.65;close.azimuth=130;close.elevation=-20
    mass=float(m.body_mass.sum());mass_label=f'机器人 {mass:.2f} kg / {mass*9.81:.1f} N'
   canvas=Image.new('RGB',(1920,1080),(16,24,35));canvas.paste(view(main),(0,90))
   pip=view(close,True);canvas.paste(pip,(700,480))
   draw=ImageDraw.Draw(canvas);draw.rectangle((698,478,1102,782),outline=(235,245,255),width=3)
   draw.rectangle((0,0,1120,90),fill=(16,24,35));draw.text((22,10),'完整机械臂与场景' if family=='fr3' else 'G1 全身行走',fill='white',font=F(32))
   draw.text((22,54),'离线回放 · 50 Hz · FEM · '+str(source_commit)[:8],fill=(180,205,225),font=F(22))
   draw.rectangle((700,480,1100,513),fill=(20,34,48));draw.text((711,482),'皮肤接触特写（半透明显示）',fill='white',font=F(20))
   rx=1140;draw.text((rx,14),title,fill='white',font=F(30));draw.text((rx,61),mass_label+f'　时间 {times[i]:.3f} s',fill=(210,225,240),font=F(23))
   passed=record.get('action_pass') is True
   # Historical incorrect task flags are never displayed as success.
   if not record.get('scoring_version') and ('usb_' in stem or 'harness' in stem):passed=False
   failed=not complete or bool(record.get('action_failures')) or (record.get('action_pass') is False) or (not passed and ('usb_' in stem or 'harness' in stem))
   status='最终动作失败 / 中断' if failed else '最终动作通过' if passed else '动作待验收'
   if cpu_failed:status='动作记录保留：CPU 物理复核未过';failed=True
   if not complete:status='求解中断：本段动作未完成'
   elif record.get('task','').startswith('pull') and not passed:
    status='保持夹持，但相对下滑超 2 mm 目标' if record.get('task_score',{}).get('held_final') else '失抓 / 物体掉落'
   if path.with_name(stem+'.timeout.json').exists():status='单步硬超时：未完成持续夹持'
   if family=='g1' and record.get('mesh_file') and Path(record['mesh_file']).name!='compact_Z4B.npz':status='diagfix 候选：轨迹完成，未替换默认' if complete else 'diagfix 候选：中断'
   draw.rounded_rectangle((rx,105,1898,145),radius=8,fill=(102,39,38) if failed else (28,87,65) if passed else (83,69,35))
   draw.text((rx+12,105),status,fill='white',font=F(25))
   fn=np.abs(W[i,:,2]) if family=='fr3' else W[i,:,2];ft=np.linalg.norm(W[i,:,:2],axis=1)
   for side in (0,1):
    text=('左指' if side==0 else '右指') if family=='fr3' else ('左脚' if side==0 else '右脚')
    draw.text((rx,160+side*42),f'{text}：'+('Fn' if family=='fr3' else 'Fz')+f' = {fn[side]:.2f} N　Ft = {ft[side]:.2f} N',fill=(100,210,230) if side==0 else (255,184,102),font=F(26))
   row=rows[min(int(steps[i]),len(rows)-1)] if rows else {}
   if family=='fr3':
    height=float(row.get('payload_motion_mm',[0,0,0])[2]) if 'payload_motion_mm' in row else 1000*(row.get('hand_position_m',[0,0,0])[2]-rows[0].get('hand_position_m',[0,0,0])[2])
    if 'relative_mm' in row:
     baseline=850 if record.get('task','').startswith(('hold','pull')) else 390 if record.get('task') in ('sphere','cylinder') else 400
     ref=rows[min(baseline,len(rows)-1)].get('relative_mm',[0,0,0]);slip=float(np.linalg.norm(np.array(row['relative_mm'])-ref))
     caption=f'抬升 {height:.2f} mm　相对移位 {slip:.2f} mm'
    else:
     reference=rows[min(200,len(rows)-1)];tip=np.array(row.get('actual_cable_tip_m',[0,0,0]))-row.get('hand_position_m',[0,0,0]);oldtip=np.array(reference.get('actual_cable_tip_m',[0,0,0]))-reference.get('hand_position_m',[0,0,0])
     caption=f'手抬升 {height:.2f} mm　末端移动 {1000*np.linalg.norm(tip-oldtip):.1f} mm'
    if 'insertion_score' in row:
     score=row['insertion_score'];caption=f'入孔 {score["depth_mm"]:.2f} mm　偏差 {np.linalg.norm(score["tip_xy_error_mm"]):.3f} mm　倾角 {score["tilt_deg"]:.2f}°'
    if hall_feedback:
     v=samples[i]
     caption=(f"滑移比 {max(v['slip_ratio']):.2f}　中心 x {v['center_x_mm'][0]:.1f} mm　目标夹力 {series[i,2]:.1f} N" if v else '等待首个霍尔样本')
    draw.text((rx,249),caption,fill='white',font=F(22))
   else:draw.text((rx,249),f'实际速度 {hud[i].get("speed_m_s",0):.3f} m/s',fill='white',font=F(24))
   draw.text((rx,281),f'原生指尖/足底帮托 = {hud[i].get("native_N",0):.3g} N',fill=(150,230,180),font=F(19))
   force_chart(draw,times,series,i,weight,family,hall_feedback)
   skin_panel(canvas,draw,skin,i,pressure_limit,family,raster,fn)
   hall_panel(draw,magnitude[i],hall_limit,family,chips,(X,boundary,low,span) if family=='g1' else None,hall_feedback)

   process.stdin.write(np.asarray(canvas).tobytes())
   if i==min(30,len(q)-1):poster=canvas.copy()
  if not complete:
   # Clearly annotated freeze, never an invented physical continuation.
   frozen=canvas.copy();fd=ImageDraw.Draw(frozen)
   fd.rectangle((20,650,680,725),fill=(115,32,32))
   fd.text((34,662),'中断前最后有效状态定格（非新增仿真）',font=F(27),fill='white')
   end_hold_frames=100
   for _ in range(end_hold_frames):process.stdin.write(np.asarray(frozen).tobytes())
 finally:
  process.stdin.close();code=process.wait();renderer.close();close_renderer.close()
 if code:raise RuntimeError('ffmpeg failed')
 if poster:poster.save(movie.with_suffix('.png'))
 return dict(render_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_commit=source_commit,CPU_audit_failed=cpu_failed,mesh_file=record.get('mesh_file'),task_type=record.get('task_score',{}).get('task',record.get('task')),source=str(path),video=str(movie),frames=len(q)+end_hold_frames,simulation_frames=len(q),end_hold_frames=end_hold_frames,fps=50,width=1920,height=1080,complete_simulation=complete,status='RENDERED',scene=str(scene),force_definition='FR3: [abs(local left Fz), abs(local right Fz), -sum(world pad Fz)]; G1: [world left Fz, world right Fz, sum(world Fz)]',hall_definition='norm(B(t)-B(first frame)); one fixed positive color scale for both sides',skin_recorded=skin is not None,skin_force_closure_max_N=float(np.max(skin['skin_force_closure_N'])) if skin is not None else None,skin_temporal_interpolated=False,pressure_display='FEM normal load / reference face area; spatial linear display; fixed positive-pressure P99 sqrt color; peak labels unclipped; see *_skin_load.npz',hall_color_scale='fixed trajectory P95; saturation is displayed; peak labels are unclipped',skin_arrows=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',default='waveE');ap.add_argument('--input',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--only',default='');a=ap.parse_args()
 folder=a.input or ROOT/'deliverables/final_release'/a.stage;out=a.output or ROOT/'deliverables/final_release/videos_waveE_fix';out.mkdir(parents=True,exist_ok=True)
 records=json.loads((out/'render_metrics.json').read_text()) if a.only and (out/'render_metrics.json').exists() else []
 for p in sorted(folder.rglob('*_video_traj.npz')):
  if a.only and a.only not in p.name:continue
  try:row=render(p,out)
  except Exception as exc:row=dict(source=str(p),status='RENDER_FAILED',error=repr(exc))
  records=[r for r in records if r.get('source')!=row.get('source')]+[row]
  (out/'render_metrics.json').write_text(json.dumps(records,ensure_ascii=False,indent=2));print(row,flush=True)
if __name__=='__main__':main()
