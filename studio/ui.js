import * as T from './three.js'
const $=id=>document.getElementById(id), num=id=>$(id).valueAsNumber
const V=(...args)=>new T.Vector3(...args), world=new T.Scene(), stage=$('stage')
const camera=new T.PerspectiveCamera(36,1,.1,5000)
camera.up.set(0,0,1)
const renderer=new T.WebGLRenderer({antialias:true,alpha:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
stage.append(renderer.domElement)
const controls=new T.OrbitControls(camera,renderer.domElement)
const render=()=>renderer.render(world,camera)
controls.addEventListener('change',render)
new ResizeObserver(()=>{
  const w=stage.clientWidth,h=stage.clientHeight
  camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false);render()
}).observe(stage)
const light=new T.DirectionalLight(0xffffff,2.2)
light.position.set(35,-20,80)
world.add(light,new T.HemisphereLight(0xffffff,0xc8d4df,2))
const grid=new T.GridHelper(400,40,0x8baab2,0xc4d2d8)
grid.rotation.x=Math.PI/2
const axes=new T.AxesHelper(20), object=new T.Group(), gripper=new T.Group()
world.add(grid,axes,object,gripper)
function solid(geo,color,parent,options={}){
  const mesh=new T.Mesh(geo,new T.MeshStandardMaterial({color,roughness:.54,metalness:.13,...options}))
  parent.add(mesh);return mesh
}
const jaws=[-1,1].map(sign=>{
  const side=new T.Group()
  gripper.add(side)
  for(const [size,at,color] of [[[20,7.4,20],[0,sign*3.7,0],0x158c82],
      [[21,4.4,22],[0,sign*9.6,0],0x314b60],[[15,8,32],[0,sign*15.8,6],0x516a7d],
      [[10,1,3],[0,sign*20,8],0xb7ced5]]){
    const block=solid(new T.BoxGeometry(...size),color,side)
    block.position.fromArray(at)
    const edges=new T.LineSegments(new T.EdgesGeometry(block.geometry),new T.LineBasicMaterial({color:0x193d50,transparent:true,opacity:.48}))
    block.add(edges)
  }
  return side
})
const pathLine=new T.Line(new T.BufferGeometry(),new T.LineDashedMaterial({color:0x534ec2,transparent:true,opacity:.8,depthTest:false,dashSize:2,gapSize:1}))
pathLine.renderOrder=2
const points=new T.Group(),focus=new T.Group()
world.add(pathLine,points,focus)
let aim=V(),buffer,original,part,radius=60,center=V(),R=new T.Matrix4(),gap=5,frames=[],picking=false,anchor=null
let job=null,playing=false,initialTime,valid=true,pointsList=[],busy=false
const initPath=()=>[[170,0,0,0],[390,0,0,35]]
const angle=['rx','ry','rz'],xyz=['cx','cy','cz']
const deg=Math.PI/180
function message(title,text){
  $('state').textContent=title;$('note').textContent=text
}
function clearGroup(group){
  for(const m of [...group.children]){
    group.remove(m);m.geometry.dispose();m.material.dispose()
  }
}
function drawInputs(){
  $('path').replaceChildren()
  for(const [i,row] of [['ms','X','Y','Z'],...pointsList].entries()){
    const div=document.createElement('div');div.className='point'
    row.forEach((v,j)=>{
      if(!i){const e=document.createElement('label');e.textContent=v;div.append(e);return}
      const el=document.createElement('input');el.type='number';el.value=v;el.step=j?1:10
      el.setAttribute('aria-label','点 '+i+' '+['ms','X','Y','Z'][j])
      el.oninput=()=>{pointsList[i-1][j]=el.valueAsNumber;refresh()}
      div.append(el)
    })
    if(i){
      const btn=document.createElement('button');btn.textContent='−';btn.disabled=pointsList.length<=2
      btn.onclick=()=>{pointsList.splice(i-1,1);drawInputs();refresh()}
      div.append(btn)
    }
    $('path').append(div)
  }
}
$('add').onclick=()=>{
  const [t,x,y,z]=pointsList.at(-1)
  pointsList.push([t+200,x,y,z]);drawInputs();refresh()
}
function reset(){
  original.computeBoundingBox()
  const v=original.boundingBox.getCenter(V()).toArray()
  xyz.forEach((id,i)=>$(id).value=v[i]);angle.forEach(id=>$(id).value=0)
  cancelPick();refresh();fit()
}
function create(){
  const geom=new T.STLLoader().parse(buffer)
  const s={mm:1,m:1000,um:.001}[$('unit').value]
  geom.scale(s,s,s)
  geom.computeBoundingBox()
  const size=geom.boundingBox.getSize(V()).toArray()
  if(!size.every(x=>Number.isFinite(x)&&x>0))throw Error('STL 尺寸无效')
  if(part){object.remove(part);part.geometry.dispose();part.material.dispose();original.dispose()}
  original=geom;part=solid(geom.clone(),0xe5a34e,object,{side:T.DoubleSide,flatShading:true})
  $('dims').textContent=size.map(v=>Number(v.toFixed(3))).join(' × ')+' mm · '+geom.attributes.position.count/3+' 面'
  reset()
}
function fit(view='iso'){
  const d=view==='front'?V(1,0,0):view==='above'?V(.0001,0,1):V(1,-.74,.58)
  controls.target.copy(aim);camera.position.copy(controls.target).addScaledVector(d.normalize(),radius*3.85/Math.min(1,camera.aspect))
  controls.update();render()
}
function plan(){
  const m=new T.Matrix3().setFromMatrix4(R).transpose().toArray()
  return {version:1,unit:$('unit').value,mass_g:num('mass'),force_N:num('force'),steps:num('steps'),
    center:center.toArray(),rotation:[m.slice(0,3),m.slice(3,6),m.slice(6)],path:pointsList,
    auto:$('auto').checked,budget_mib:num('budget'),allow_proxy:$('proxy').checked}
}
function validate(){
  const n=num('steps')
  if(!Number.isInteger(n)||n<1650||n>10000)return '总时长须为 1650–10000 ms 的整数'
  if(!(num('mass')>0&&num('mass')<=10000&&num('force')>0&&num('force')<=70))return '请检查质量和每指目标力（0–70 N）'
  if(!original.boundingBox.containsPoint(center))return '抓取中心超出物体范围'
  if(gap>32.6)return '超出夹爪开度，请旋转物体或调整中心'
  if(grid.position.z>=0)return '抓取中心应在物体底面以上'
  if(!Number.isInteger(num('budget'))||num('budget')!==0&&(!$('auto').checked||num('budget')<512))return '自定义预算需要开启调优，最低 512 MiB'
  if(pointsList.length>64)return '轨迹点上限为 64'
  for(const [i,row] of pointsList.entries()){
    if(!row.every(Number.isFinite)||row[0]>n||row[3]<0||row.slice(1).some(v=>Math.abs(v)>100))return '请检查轨迹范围、时间及高度'
    if(!i&&(row[0]<100||row.slice(1).some(v=>v!==0)))return '首点位移应为 0，夹紧时间至少 100 ms'
    if(i){
      const prev=pointsList[i-1],t=row[0]-prev[0]
      if(t<10||V().fromArray(row,1).distanceTo(V().fromArray(prev,1))>.35*t)return '轨迹点至少相隔 10 ms，移动速度不超过 350 mm/s'
    }
  }
  return ''
}
function refresh(){
  if(!part)return
  if(picking)cancelPick()
  if(location.hash&&!busy)history.replaceState(null,'',location.pathname)
  playing=false;frames=[];$('links').replaceChildren();$('progress').value=0
  $('scrub').value=0;$('scrub').max=num('steps')||1700
  if([...angle,...xyz].some(id=>!Number.isFinite(num(id)))){
    $('run').disabled=true;message('请输入完整的姿态参数','坐标为 mm，旋转为度');return
  }
  center=V(...xyz.map(num));R.makeRotationFromEuler(new T.Euler(...angle.map(k=>num(k)*deg),'XYZ'))
  part.position.copy(center).negate().applyMatrix4(R);part.quaternion.setFromRotationMatrix(R)
  object.position.set(0,0,0);object.quaternion.identity();object.updateMatrixWorld(true)
  const box=new T.Box3().setFromObject(part,true)
  gap=Math.max(-box.min.y,box.max.y)
  grid.position.z=box.min.z
  axes.position.set(box.min.x-15,-gap-15,box.min.z+.01)
  const sceneBox=box.clone()
  for(const w of pointsList.filter(row=>row.every(Number.isFinite))){
    sceneBox.union(box.clone().translate(V().fromArray(w,1)))
  }
  aim=sceneBox.getCenter(V())
  radius=Math.max(44,sceneBox.getSize(V()).length()*.53,gap+27)
  $('width').textContent='夹持净宽 '+(gap*2).toFixed(2)+' mm'
  const problem=validate();valid=!problem;$('run').disabled=!valid
  message(problem?'方案需要调整':'准备就绪',problem||'实际接触由 FEM 求解。预演仅显示夹爪的目标位移。')
  clearGroup(points)
  const vs=pointsList.filter(row=>row.every(Number.isFinite)).map(w=>V().fromArray(w,1))
  for(const [i,v] of vs.entries()){
    const handle=solid(new T.SphereGeometry(i?1.5:.85,16,12),0x6b67c7,points,{transparent:true,depthTest:false})
    handle.position.copy(v);handle.renderOrder=3;handle.userData.index=i
  }
  pathLine.geometry.dispose();pathLine.geometry=new T.BufferGeometry().setFromPoints(vs);pathLine.computeLineDistances()
  show(0)
}
function show(ms){
  $('scrub').value=ms;$('clock').textContent=Math.round(ms)+' ms'
  $('mode').textContent=frames.length?'求解回放':'姿态预览'
  $('play').textContent=playing?'暂停':frames.length?'▶ 回放':'▶ 预演'
  const pos=gripper.position
  pos.set(0,0,0);object.position.set(0,0,0);object.quaternion.identity()
  let half=[gap+.15,gap+.15]
  if(frames.length){
    const f=frames[Math.min(frames.length-1,Math.round(ms/10))]
    pos.fromArray(f[3]);object.position.fromArray(f[1])
    const [w,x,y,z]=f[2];object.quaternion.set(x,y,z,w)
    half=f[4].map(q=>Math.max(.1,q-5.6))
    $('width').textContent='左右指力 '+f[5].map(v=>v.toFixed(2)).join(' / ')+' N'
  } else if(valid){
    for(let i=1;i<pointsList.length;i++){
      const a=pointsList[i-1],b=pointsList[i]
      if(ms<a[0])break
      pos.fromArray(a,1).lerp(V().fromArray(b,1),Math.min(1,(ms-a[0])/(b[0]-a[0])))
    }
  }
  jaws.forEach((jaw,i)=>jaw.position.y=(i?1:-1)*half[i])
  render()
}
function animate(t){
  if(!playing)return
  const ms=Math.max(0,(t-initialTime)*.5)
  if(ms>=+$('scrub').max)playing=false
  show(Math.min(ms,+$('scrub').max))
  if(playing)requestAnimationFrame(animate)
}
$('scrub').oninput=()=>{playing=false;show(num('scrub'))}
$('play').onclick=()=>{
  playing=!playing
  initialTime=performance.now()-2*(num('scrub')>=+$('scrub').max?0:num('scrub'))
  if(playing)requestAnimationFrame(animate);else show(num('scrub'))
}
function cancelPick(){
  anchor=null;picking=false;clearGroup(focus);$('pick').textContent='在模型上选取两个夹持点'
  $('hint').textContent='选择相对的两个面，连线将对齐夹爪闭合方向。也可直接编辑坐标。'
  gripper.visible=true;points.visible=true;pathLine.visible=true;renderer.domElement.style.cursor='';render()
}
$('pick').onclick=()=>{
  if(picking)return cancelPick()
  refresh();picking=true;gripper.visible=false;points.visible=false;pathLine.visible=false
  $('pick').textContent='取消选点';$('hint').textContent='点击第一处接触面。可旋转视角找到背面。'
  renderer.domElement.style.cursor='crosshair';render()
}
// Drag a waypoint in the camera plane. The plan and the numerical inputs use the same mm frame.
let drag
function pointerRay(e){
  const rect=renderer.domElement.getBoundingClientRect()
  const ray=new T.Raycaster()
  ray.setFromCamera(new T.Vector2(2*(e.clientX-rect.left)/rect.width-1,1-2*(e.clientY-rect.top)/rect.height),camera)
  return ray
}
renderer.domElement.addEventListener('pointerdown',e=>{
  if(e.button||picking||busy||playing||frames.length)return
  const ray=pointerRay(e),hit=ray.intersectObjects(points.children)[0]
  if(!hit||!hit.object.userData.index)return
  const start=hit.object.position.clone()
  const plane=new T.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(V()),start)
  const offset=start.clone().sub(ray.ray.intersectPlane(plane,V()))
  drag={i:hit.object.userData.index,plane,offset}
  e.stopImmediatePropagation()
  renderer.domElement.setPointerCapture(e.pointerId)
  renderer.domElement.style.cursor='grabbing'
},true)
renderer.domElement.addEventListener('pointermove',e=>{
  if(!drag)return
  const v=pointerRay(e).ray.intersectPlane(drag.plane,V())
  if(!v)return
  v.add(drag.offset).clamp(V(-100,-100,0),V(100,100,100))
  pointsList[drag.i]=[pointsList[drag.i][0],...v.toArray().map(a=>Math.round(a*10)/10)]
  drawInputs();refresh();e.stopImmediatePropagation()
},true)
for(const evt of ['pointerup','pointercancel','lostpointercapture'])
  renderer.domElement.addEventListener(evt,e=>{
    if(drag){drag=null;renderer.domElement.style.cursor='';e.stopImmediatePropagation()}
  },true)
let down
renderer.domElement.addEventListener('pointerdown',e=>down=[e.clientX,e.clientY])
renderer.domElement.addEventListener('pointerup',e=>{
  if(!picking||!down||e.button||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return
  const ray=pointerRay(e)
  const hit=ray.intersectObject(part)[0]
  if(!hit)return
  if(!anchor){
    anchor=hit.point.clone()
    solid(new T.SphereGeometry(1.1),0xe2444b,focus).position.copy(anchor)
    $('hint').textContent='已选第一点。请旋转视角并点击对侧的第二点。';render();return
  }
  if(anchor.distanceTo(hit.point)<.5){$('hint').textContent='两个点过近，请在对侧选择第二个点。';return}
  const c=part.worldToLocal(anchor.clone().lerp(hit.point,.5))
  const axis=hit.point.clone().sub(anchor).normalize()
  if(axis.y<0)axis.negate()
  const q=new T.Quaternion().setFromUnitVectors(axis,V(0,1,0)).multiply(part.quaternion)
  const euler=new T.Euler().setFromQuaternion(q,'XYZ')
  xyz.forEach((k,i)=>$(k).value=c.getComponent(i).toFixed(5))
  angle.forEach((k,i)=>$(k).value=(euler.toArray()[i]/deg).toFixed(6))
  cancelPick();refresh();fit()
})
function accept(buf,name){
  if(buf.byteLength>20971520)throw Error('文件上限 20 MiB')
  const previous=buffer
  try{buffer=buf;create();$('name').textContent=name}
  catch(e){buffer=previous;throw e}
}
async function loadFile(file){
  if(!file||busy)return
  try{accept(await file.arrayBuffer(),file.name)}catch(e){$('run').disabled=true;message('无法加载 STL',String(e))}
}
async function demo(){
  $('unit').value='mm';$('mass').value='50';$('force').value='4';$('steps').value='1700'
  pointsList=initPath();drawInputs();accept(await(await fetch('/example.stl')).arrayBuffer(),'圆柱 · 10 × 62.5 mm')
}
$('file').onchange=e=>loadFile(e.target.files[0])
$('demo').onclick=demo
$('drop').ondragover=e=>e.preventDefault()
$('drop').ondrop=e=>{e.preventDefault();loadFile(e.dataTransfer.files[0])}
$('unit').onchange=create
$('center').onclick=reset
for(const id of [...angle,...xyz,'steps','mass','force','proxy','auto','budget'])$(id).oninput=()=>{cancelPick();refresh()}
for(const id of ['above','front','fit'])$(id).onclick=()=>fit(id)
function encoded(){
  let s='',a=new Uint8Array(buffer)
  for(let i=0;i<a.length;i+=32768)s+=String.fromCharCode(...a.subarray(i,i+32768))
  return btoa(s)
}
$('plan').onclick=()=>{
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([JSON.stringify({...plan(),stl:encoded()})],{type:'application/json'}))
  link.download='fr3-plan.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000)
}
function restore(p,buf){
  $('unit').value=p.unit;$('mass').value=p.mass_g;$('force').value=p.force_N;$('steps').value=p.steps
  $('budget').value=p.budget_mib||0;$('auto').checked=p.auto;$('proxy').checked=p.allow_proxy
  pointsList=p.path;drawInputs();accept(buf,'已载入抓取方案')
  xyz.forEach((k,i)=>$(k).value=p.center[i])
  const rot=new T.Matrix4().set(...p.rotation[0],0,...p.rotation[1],0,...p.rotation[2],0,0,0,0,1)
  const euler=new T.Euler().setFromRotationMatrix(rot,'XYZ')
  angle.forEach((k,i)=>$(k).value=euler.toArray()[i]/deg)
  refresh();fit()
}
$('load').onchange=async e=>{
  try{
    const p=JSON.parse(await e.target.files[0].text())
    if(p.version!==1||p.stl.length>28000000||!Array.isArray(p.path)||p.path.length>64||p.path.some(row=>row.length!==4))throw Error('无效的方案文件')
    restore(p,Uint8Array.from(atob(p.stl),c=>c.charCodeAt(0)).buffer)
  }catch(err){message('无法读取方案',String(err))}
}
async function api(path,data){
  const res=await fetch(path,data?{method:'POST',headers:{'Content-Type':'application/json','X-Studio':'1'},body:JSON.stringify(data)}:{})
  if(!res.ok)throw Error('HTTP '+res.status)
  return res.json()
}
function lock(yes){
  busy=yes
  $('settings').disabled=$('tune').disabled=$('load').disabled=yes
  document.querySelector('.import').classList.toggle('disabled',yes)
  $('run').disabled=!yes&&!valid;$('run').classList.toggle('stop',yes)
  $('run').textContent=yes?'停止任务':'运行仿真 ↗'
}
function linkRecent(id){
  const a=document.createElement('a')
  a.href='/#'+id;a.textContent='最近一次任务';a.target='_blank';$('links').append(a)
}
function link(label,file){
  const a=document.createElement('a');a.href='/jobs/'+job+'/'+file;a.textContent=label;a.download=file
  $('links').append(a)
}
async function watch(){
  const root='/jobs/'+job+'/'
  try{
    const r=await api(root+'status')
    const label={queued:'任务排队',checking:'检查 STL 拓扑',tuning:'校验 GPU 配置',running:'正在求解',passed:'抓取通过',failed:'抓取未通过',error:'运行错误',cancelled:'已停止',tuned:'调优完成'}
    $('progress').max=r.steps||num('steps');$('progress').value=r.done||0
    const tail=r.force?' · 每指 '+r.force.map(x=>x.toFixed(2)).join(' / ')+' N · 高度 '+r.height.toFixed(1)+' mm':''
    message(label[r.phase],r.error||'')
    if(['running','queued','checking','tuning'].includes(r.phase)){
      $('note').textContent=r.phase==='running'?(r.done||0)+' / '+r.steps+' 步'+tail:'仿真准备中，首次调优会比较多个配置。'
      setTimeout(watch,850);return
    }
    $('links').replaceChildren()
    link('日志','run.log')
    if(r.report){
      link('配置','config.json');link('结果',''+r.report);link('模型','object_mm.stl');link('轨迹','trajectory.json')
    }
    if(r.score){
      frames=await api(root+'replay.json')
      if(frames.length){
        playing=false;$('scrub').max=frames.at(-1)[0];show(+$('scrub').max)
      }
      $('note').textContent=r.error||('保持窗 '+r.score.holding_window_s.toFixed(3)+' s · 相对滑移 '+(r.score.relative_slip_mm?.toFixed(3)??'—')+' mm · 抬升达标 '+(r.score.lifted?'是':'否')+' · 双指承载且离台 '+(r.score.held?'是':'否'))
    }
    if(r.phase==='tuned')$('note').textContent='已选择 '+r.chosen+' · 综合耗时 '+r.scores[r.chosen].toFixed(2)+' ms'
    lock(false)
  }catch(e){message('连接中断，正在重试',String(e));setTimeout(watch,2000)}
}
async function start(only){
  if(busy){
    if(job)await api('/stop',{id:job})
    return
  }
  if(picking||(!only&&!valid)){message('请完成姿态选择','先选完两点或取消选点。');return}
  if(!only){frames=[];fit();show(0)}
  lock(true);job=null;playing=false;$('links').replaceChildren()
  message('准备任务','上传到本机求解服务…')
  try{
    const r=await api('/run',only?{tune_only:true,budget_mib:num('budget')}:{...plan(),stl:encoded()})
    if(!r.id)throw Error(r.error)
    job=r.id;history.replaceState(null,'','#'+job);watch()
  }catch(e){lock(false);message('任务未创建',String(e))}
}
$('run').onclick=()=>start(false);$('tune').onclick=()=>start(true)
async function boot(){
  const previous=location.hash.slice(1)
  const info=await api('/device');$('gpu').textContent=info.gpu.replace('NVIDIA GeForce ','')
  await demo()
  let id=previous
  if(!id&&info.current){
    const recent=await api('/jobs/'+info.current+'/status')
    if(['queued','running','checking','tuning'].includes(recent.phase))id=info.current
    else linkRecent(info.current)
  }
  if(id&&/^[a-f0-9]{32}$/.test(id)){
    const url='/jobs/'+id+'/'
    const p=await api(url+'plan.json')
    if(!p.tune_only)restore(p,await(await fetch(url+'source.stl')).arrayBuffer())
    job=id;history.replaceState(null,'','#'+job);lock(true);watch()
  }
}
boot().catch(e=>message('初始化失败',String(e)))
