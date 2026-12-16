import * as T from './three.js'
const $=id=>document.getElementById(id), num=id=>$(id).valueAsNumber
const V=(...args)=>new T.Vector3(...args), world=new T.Scene(), stage=$('stage')
const camera=new T.PerspectiveCamera(29,1,.1,5000)
camera.up.set(0,0,1)
const renderer=new T.WebGLRenderer({antialias:true,alpha:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
stage.append(renderer.domElement)
const controls=new T.OrbitControls(camera,renderer.domElement)
// Native CAD coordinates, millimetres. The tool centre is halfway between
// left_face and right_face. Hand frame at the FR3 home pose = diag(1,-1,-1).
const render=()=>{
  renderer.render(world,camera)
  const gizmo=$('gizmo')
  if(gizmo){
    for(const [i,key] of ['X','Y','Z'].entries()){
      const v=V().setComponent(i,1).applyQuaternion(camera.quaternion.clone().invert())
      const x=44+31*v.x,y=44-31*v.y,g=$('axis'+key)
      g.setAttribute('transform','translate('+x+' '+y+')')
      const line=$('line'+key)
      line.setAttribute('x2',x);line.setAttribute('y2',y)
    }
  }
}
controls.addEventListener('change',render)
new ResizeObserver(()=>{
  const w=stage.clientWidth,h=stage.clientHeight
  if(!w||!h)return
  camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false);render()
}).observe(stage)
renderer.domElement.setAttribute('aria-label','FR3 夹爪与抓取物体的三维视图')
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFSoftShadowMap
const light=new T.DirectionalLight(0xfff9ee,1.33)
light.position.set(165,-115,340)
light.castShadow=true
light.shadow.mapSize.set(1024,1024)
Object.assign(light.shadow.camera,{left:-167,right:167,top:167,bottom:-167,near:10,far:720})
light.shadow.normalBias=.095
light.shadow.bias=-.0003
light.shadow.camera.updateProjectionMatrix()
const fill=new T.DirectionalLight(0xe3efff,1.05)
fill.position.set(-110,90,210)
world.add(light,fill,new T.HemisphereLight(0xf1f6ff,0xadbbd2,.88))
const env=new T.RoomEnvironment(),generator=new T.PMREMGenerator(renderer)
world.environment=generator.fromScene(env,.045).texture
world.environmentIntensity=.56
generator.dispose();env.dispose()
const grid=new T.Group(), object=new T.Group(), gripper=new T.Group()
world.add(grid,object,gripper)
const floor=new T.GridHelper(1200,120,0x8599b6,0x93a7c0)
floor.rotation.x=Math.PI/2
floor.material.transparent=true;floor.material.opacity=.32;floor.material.depthWrite=false
floor.material.onBeforeCompile=s=>{
  s.vertexShader='varying vec2 falloff;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nfalloff = position.xz;')
  s.fragmentShader='varying vec2 falloff;\n'+s.fragmentShader.replace('#include <opaque_fragment>','diffuseColor.a *= 1.0-smoothstep(95.0,355.0,length(falloff));\n#include <opaque_fragment>')
}
grid.add(floor)
const ground=new T.Mesh(new T.PlaneGeometry(1350,1350),new T.ShadowMaterial({opacity:.043,color:0x24385b,depthWrite:false}))
ground.receiveShadow=true;ground.position.z=.01;grid.add(ground)
const paint=document.createElement('canvas');paint.width=paint.height=128
const ink=paint.getContext('2d'),fade=ink.createRadialGradient(64,64,1,64,64,64)
fade.addColorStop(0,'rgba(27,43,70,.6)');fade.addColorStop(.4,'rgba(27,43,70,.19)');fade.addColorStop(1,'rgba(27,43,70,0)')
ink.fillStyle=fade;ink.fillRect(0,0,128,128)
const smudge=new T.CanvasTexture(paint);smudge.colorSpace=T.SRGBColorSpace
function shade(w,h){
  const mesh=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:smudge,transparent:true,depthWrite:false}))
  grid.add(mesh);mesh.position.z=.03;return mesh
}
const contactShadow=shade(1,1),softShadow=shade(130,248)
softShadow.material.opacity=.28
function solid(geo,color,parent,options={}){
  const mesh=new T.Mesh(geo,new T.MeshStandardMaterial({color,roughness:.43,metalness:.07,...options}))
  mesh.castShadow=mesh.receiveShadow=true
  parent.add(mesh);return mesh
}
const palm=new T.Group(),jaws=[],layers=[]
gripper.add(palm)
function rounded(parent,size,pos,color,r=.35,options={}){
  const m=solid(new T.RoundedBoxGeometry(...size,2,r),color,parent,options)
  m.position.set(...pos);return m
}
// Millimetres from the FR3 bore to the v12A pad centre and film exterior.
const padY=2,faceZ=15.1,jawZero=faceZ-9.4,axial=45.00236235-padY
const handToFace=58.4+axial
async function mountHand(){
  const dae=new T.ColladaLoader(),stl=new T.STLLoader()
  const [body,digit,plate,hardware,bond,pads,silicone]=await Promise.all([
    dae.loadAsync('/hand.dae'),dae.loadAsync('/finger.dae'),
    ...['adapter','hardware','bond','pads','silicone'].map(key=>stl.loadAsync('/v12a_'+key+'.stl'))
  ])
  // Bore frame (X across, Y toward wrist, Z inward) to the negative-Y jaw.
  const frame=new T.Matrix4().set(-1,0,0,0, 0,0,1,-faceZ, 0,1,0,-padY, 0,0,0,1)
  for(const geo of [plate,hardware,bond,pads,silicone])geo.applyMatrix4(frame)
  function parts(asset){
    const geometries=[]
    // Read the geometry in its native Z-up frame, before the loader's Y-up scene transform.
    asset.scene.traverse(o=>{
      if(!o.isMesh)return
      const geo=o.geometry.clone().scale(1000,1000,1000)
      geo.computeBoundingBox()
      geometries.push(geo)
    })
    return geometries
  }
  const hand=parts(body),finger=parts(digit).find(g=>g.boundingBox.min.z<2)
  if(hand.length!==5||!finger)throw Error('FR3 外形文件与装配不匹配')
  for(const geo of hand){
    const box=geo.boundingBox,span=box.getSize(V())
    const shell=span.y>190,flange=span.x>61
    const color=shell?0xe3e7ee:flange?0x8796a8:span.x>20?0x3b485b:0x232c39
    const m=solid(T.toCreasedNormals(geo,.38),color,palm,{metalness:shell?.19:.53,roughness:shell?.34:.4})
    m.rotation.x=Math.PI
    m.position.z=handToFace
  }
  // Use only the metal finger. The original rubber tip is replaced by v12A.
  const knuckle=T.toCreasedNormals(finger,.6),adapter=T.toCreasedNormals(plate,.55)
  for(const sign of [-1,1]){
    const jaw=new T.Group()
    if(sign>0)jaw.rotation.z=Math.PI
    gripper.add(jaw);jaws.push(jaw)
    const bone=solid(knuckle,0x465269,jaw,{metalness:.63,roughness:.32})
    bone.rotation.x=Math.PI;bone.position.set(0,-jawZero,axial)
    const mount=new T.Group(),board=new T.Group(),gel=new T.Group(),film=new T.Group()
    jaw.add(mount,board,gel,film)
    layers.push({jaw,bone,mount,board,gel,film})
    solid(adapter,0x8090a4,mount,{roughness:.47})
    solid(hardware,0xd9caa2,mount,{roughness:.48})
    solid(bond,0xc3c6c4,mount,{polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1})
    rounded(board,[22,1.6,25],[0,6.9-faceZ,3.5-padY],0x12565a,.12)
    solid(pads,0xe4b65e,board,{metalness:.55,roughness:.35})
    for(const x of [-6,0,6])for(const z of [-6,0,6]){
      rounded(board,[3,1,3],[x,8.2-faceZ,z],0x1c273b,.09)
    }
    solid(silicone,0x62b7db,gel,{roughness:.28,transparent:true,opacity:.75,depthWrite:false})
    rounded(film,[20,.4,20],[0,-.2,0],0x243e6a,.15,{roughness:.49})
  }
}
const pathLine=new T.Line(new T.BufferGeometry(),new T.LineDashedMaterial({color:0x7754ee,transparent:true,opacity:.8,depthTest:false,dashSize:2,gapSize:1}))
pathLine.renderOrder=2
const points=new T.Group(),focus=new T.Group()
world.add(pathLine,points,focus)
let aim=V(),buffer,original,part,radius=60,center=V(),R=new T.Matrix4(),gap=5,frames=[],picking=false,anchor=null
let job=null,playing=false,initialTime,valid=true,pointsList=[],busy=false
const initPath=()=>[[170,0,0,0],[390,0,0,35]]
const angle=['rx','ry','rz'],xyz=['cx','cy','cz']
const deg=Math.PI/180
function message(title,text){
  document.body.dataset.status=/错误|未通过|中断|无法|未创建|调整|请输入|请完成/.test(title)?'error':busy&&/求解|排队|校验|准备任务|检查/.test(title)?'busy':'ok'
  $('state').textContent=title;$('note').textContent=text
}
function clearGroup(group){
  for(const m of [...group.children]){
    group.remove(m);m.geometry.dispose();m.material.dispose()
  }
}
let yaws=[0,0], region=null, single=false
const finish=()=>$('finish').value
const preset=(path,turns,end,duration)=>{
  pointsList=path;yaws=turns;$('finish').value=end;$('steps').value=duration
  drawInputs();refresh();fit()
}
$('lift').onclick=()=>preset(initPath(),[0,0],'legacy',1700)
$('carry').onclick=()=>preset([[200,0,0,0],[650,0,0,15],[1150,12,0,15]],[0,0,15],'hold',1850)
$('place').onclick=()=>preset([[200,0,0,0],[650,0,0,15],[1150,12,0,15],[1450,12,0,15],[2000,12,0,0]],[0,0,15,15,15],'release',2700)
function names(){
  return pointsList.map((r,i)=>{
    if(!i)return '夹紧'
    const p=pointsList[i-1],steps=[]
    if(r[3]!==p[3])steps.push(r[3]>p[3]?'抬升':'下降')
    if(r[1]!==p[1]||r[2]!==p[2])steps.push('移送')
    if(yaws[i]!==yaws[i-1])steps.push('转向')
    return steps.join(' + ')||'暂停'
  }).concat(finish()==='release'?'放置松开':'保持')
}
function sequence(){
  $('sequence').replaceChildren()
  names().forEach((name,i)=>{
    const btn=document.createElement('button')
    const duration=num('steps')
    const t=pointsList[i]?.[0]??duration
    const span=Math.max(0,t-(pointsList[i-1]?.[0]??0))
    btn.textContent=name
    btn.title=name+' · '+span+' ms'
    btn.dataset.type=name==='夹紧'?'grip':name.includes('放置')?'release':/保持|暂停/.test(name)?'rest':'raise'
    btn.style.flexGrow=span
    btn.onclick=()=>{playing=false;show(pointsList[i]?.[0]??num('steps'))}
    $('sequence').append(btn)
  })
  $('ticks').replaceChildren()
  const n=num('steps')||0
  $('duration').textContent=n+' ms'
  for(let i=0;i<=5;i++){
    const label=document.createElement('span')
    label.style.left=i*20+'%';label.textContent=((i*n)/5000).toFixed(2)+'s'
    $('ticks').append(label)
  }
  const key={legacy:'lift',hold:'carry',release:'place'}[finish()]
  for(const id of ['lift','carry','place'])$(id).classList.toggle('chosen',id===key)
  $('contract').textContent=finish()==='legacy'?'标准验收从 650 ms 开始，须抬升至少 30 mm 且保持 1 秒。自定义动作可切换末点验收方式。':
    '首段先抬升，允许分段移动和旋转。'+(finish()==='release'?'末点 Z 应为 0，至少预留 500 ms，桌面承重后才松开。':'末点高度至少 5 mm，至少预留 200 ms。')
}
function append(action){
  const [t,x,y,z]=pointsList.at(-1),yaw=yaws.at(-1)
  if(pointsList.length>=64)return
  const next={
    wait:[t+300,x,y,z],lift:[t+400,x,y,z+10],move:[t+400,x+10,y,z],
    turn:[t+450,x,y,z],lower:[t+Math.max(350,Math.ceil(z*36)),x,y,0],raw:[t+200,x,y,z]
  }[action]
  pointsList.push(next);yaws.push(yaw+(action==='turn'?15:0))
  if(action!=='raw')$('finish').value=action==='lower'?'release':'hold'
  $('steps').value=Math.max(num('steps'),next[0]+(finish()==='release'?700:400))
  drawInputs();refresh();fit()
}
$('finish').onchange=()=>refresh()
$('append').onclick=()=>append($('action').value)
$('add').onclick=()=>append('raw')
function drawInputs(){
  $('path').replaceChildren()
  const columns=['ms','X','Y','Z','转角']
  for(const [i,row] of [columns,...pointsList.map((p,j)=>[...p,yaws[j]])].entries()){
    const div=document.createElement('div');div.className='point'
    row.forEach((v,j)=>{
      if(!i){const e=document.createElement('span');e.textContent=v;div.append(e);return}
      const el=document.createElement('input');el.type='number';el.value=v;el.step=j?1:10
      el.setAttribute('aria-label','点 '+i+' '+columns[j])
      el.oninput=()=>{
        if(j===4){
          yaws[i-1]=el.valueAsNumber
          if(finish()==='legacy'&&el.valueAsNumber)$('finish').value='hold'
        }else pointsList[i-1][j]=el.valueAsNumber
        refresh()
      }
      div.append(el)
    })
    if(i){
      const btn=document.createElement('button');btn.textContent='−';btn.disabled=i===1||pointsList.length<=2
      btn.title='删除点 '+i
      btn.onclick=()=>{pointsList.splice(i-1,1);yaws.splice(i-1,1);drawInputs();refresh()}
      div.append(btn)
    }
    $('path').append(div)
  }
}
const markers=new T.Group()
const measured=new T.Group()
object.add(markers,measured)
function showCenters(c){
  clearGroup(measured)
  if(!c)return
  if(!c.valid){$('hint').textContent+=' 夹紧时承载不足或力校核失败，无法定位载荷中心。';return}
  for(const value of c.centers){
    const dot=solid(new T.SphereGeometry(.6,18,12),0x0772ea,measured,{depthTest:false,emissive:0x145bb5})
    dot.position.fromArray(value.object_mm);dot.renderOrder=8
  }
  $('hint').textContent='蓝点为夹紧末帧的 FEM 法向载荷中心。'+(c.error_mm?'与所选两点的距离为 '+c.error_mm.map(x=>x.toFixed(2)).join(' / ')+' mm。':'')
}
function mark(){
  clearGroup(markers);clearGroup(measured)
  if(!region){$('hint').textContent='点选夹持部位，或拖动高度滑块。橙红色标记为目标。';return}
  const ends=region.map(p=>V().fromArray(p).sub(center).applyMatrix4(R))
  for(const p of ends){
    const dot=solid(new T.SphereGeometry(Math.max(.6,Math.min(1.3,radius*.018)),20,12),0xe94e31,markers,{depthTest:false,emissive:0x9c3518})
    dot.position.copy(p);dot.renderOrder=6
  }
  const line=new T.Line(new T.BufferGeometry().setFromPoints(ends),new T.LineBasicMaterial({color:0xef613c,depthTest:false}))
  line.renderOrder=5;markers.add(line)
  const span=ends[0].distanceTo(ends[1])
  $('hint').textContent='已标记两个表面点 · 间距 '+span.toFixed(2)+' mm。'+
    (span<gap*2-.5?'其他部位更宽，可能先接触指垫。':'接触位置由仿真决定。')
}
function choose(a,b){
  if(a.distanceTo(b)<.5){$('hint').textContent='两点太近，请选对侧。';return}
  const selected=[a,b].map(p=>part.worldToLocal(p.clone()).toArray())
  const c=V().fromArray(selected[0]).lerp(V().fromArray(selected[1]),.5)
  const axis=b.clone().sub(a).normalize()
  if(axis.y<0)axis.negate()
  const q=new T.Quaternion().setFromUnitVectors(axis,V(0,1,0)).multiply(part.quaternion)
  const euler=new T.Euler().setFromQuaternion(q,'XYZ')
  xyz.forEach((k,i)=>$(k).value=c.getComponent(i).toFixed(6))
  angle.forEach((k,i)=>$(k).value=(euler.toArray()[i]/deg).toFixed(7))
  const localView=cameraView==='detail'||exploded;region=selected;cancelPick();refresh();fit(localView?cameraView:'fit')
}
function slice(){
  const requested=num('height')
  cancelPick();refresh()
  const box=new T.Box3().setFromObject(part,true)
  const start=box.getCenter(V())
  start.z=box.min.z+(box.max.z-box.min.z)*requested/100
  start.y=box.min.y-1
  const hits=new T.Raycaster(start,V(0,1,0)).intersectObject(part)
  if(hits.length<2||hits[0].point.distanceTo(hits.at(-1).point)<.5){
    $('hint').textContent='该高度中心线没有穿过物体，保留原方案。请点选表面。';return
  }
  choose(hits[0].point,hits.at(-1).point)
}
$('height').oninput=()=>{$('level').textContent=num('height')+'%';slice()}
$('slice').onclick=slice
$('single').onclick=()=>{
  if(picking){const wasSingle=single;cancelPick();if(wasSingle)return fit('detail')}
  $('pick').click();single=true;$('hint').textContent='点选希望夹住的位置，将沿表面法线寻找另一侧。';visibleParts()
}
function reset(){
  region=null;$('height').value=50;$('level').textContent='50%'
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
  original=geom
  // Preserve vertices for raycasting. Only shading normals are smoothed.
  part=solid(geom.attributes.position.count<240000?T.toCreasedNormals(geom,.47):geom.clone(),0xfd8b30,object,{side:T.DoubleSide,metalness:.32,roughness:.32})
  contactShadow.scale.set(Math.max(24,2.8*size[0]),Math.max(24,2.8*size[1]),1)
  $('dims').textContent=size.map(v=>Number(v.toFixed(3))).join(' × ')+' mm · '+geom.attributes.position.count/3+' 面'
  reset()
}
// Recorded joint angles drive the full-arm view. In the editor only, use
// damped IK to illustrate the commanded tool pose without running MuJoCo.
const arm=new T.Group(),links=Array.from({length:8},()=>new T.Group())
world.add(arm);arm.add(...links);arm.visible=false
const basePlate=rounded(arm,[240,200,20],[0,0,-40],0xa7bacf,3,{metalness:.32})
const tableLegs=[]
for(const x of [-98,98])for(const y of [-78,78]){
  tableLegs.push(rounded(arm,[24,24,1],[x,y,0],0x75869c,.35,{metalness:.48}))
  const foot=rounded(arm,[30,30,10],[x,y,0],0x36465d,2)
  const shadow=shade(140,140)
  arm.add(shadow)
  shadow.position.set(x,y,1)
  tableLegs.at(-1).userData={foot,shadow}
}
const armFloor=new T.GridHelper(2400,60,0x91a6c0,0x9eafc6)
armFloor.material.transparent=true;armFloor.material.opacity=.28
armFloor.rotation.x=Math.PI/2;arm.add(armFloor)
const axisX=V(1,0,0),axisZ=V(0,0,1)
const home=[0,-Math.PI/4,0,-3*Math.PI/4,0,Math.PI/2,Math.PI/4]
const transforms=[[0,0,333,0],[0,0,0,-1],[0,-316,0,1],[82.5,0,0,1],[-82.5,384,0,-1],[0,0,0,1],[88,0,0,1]]
const limits=[[-2.9007,2.9007],[-1.8361,1.8361],[-2.9007,2.9007],[-3.077,-.1169],[-2.8763,2.8763],[.4398,4.6216],[-3.0508,3.0508]]
const around=(v,t)=>new T.Quaternion().setFromAxisAngle(v,t)
const origin=V()
function kinematics(angles){
  const q=new T.Quaternion(),pos=origin.clone(),axes=[]
  links[0].position.copy(pos)
  transforms.forEach(([x,y,z,a],i)=>{
    pos.add(V(x,y,z).applyQuaternion(q))
    q.multiply(around(axisX,a*Math.PI/2)).multiply(around(axisZ,angles[i]))
    const link=links[i+1]
    link.position.copy(pos);link.quaternion.copy(q)
    axes.push(axisZ.clone().applyQuaternion(q))
  })
  pos.add(V(0,0,107+handToFace).applyQuaternion(q))
  q.multiply(around(axisZ,-Math.PI/4)).multiply(around(axisX,Math.PI))
  return {pos,q,axes}
}
origin.copy(kinematics(home).pos).negate()
armFloor.position.z=origin.z
armFloor.material.depthWrite=false
armFloor.material.onBeforeCompile=shader=>{
  floor.material.onBeforeCompile(shader)
  shader.fragmentShader=shader.fragmentShader.replace('95.0,355.0','410.0,1120.0')
}
const baseShadow=shade(535,480)
arm.add(baseShadow)
baseShadow.position.copy(origin);baseShadow.position.z+=1
let armAssets,jointSamples=[],robotReady=false
async function loadArm(){
  if(!armAssets)armAssets=new T.GLTFLoader().loadAsync('/fr3.glb').then(({scene})=>{
    scene.traverse(m=>{
      if(!m.isMesh)return
      const index=Number(m.name.match(/^link(\d)/)[1])
      const piece=m.clone();piece.castShadow=piece.receiveShadow=true
      links[index].add(piece)
    })
    robotReady=true
  }).catch(e=>{armAssets=null;throw e})
  await armAssets
}
function jointsAt(ms){
  const j=jointSamples.findIndex(s=>s[0]>=ms)
  if(j<0)return jointSamples.at(-1)[1]
  if(!j)return jointSamples[0][1]
  const [a,start]=jointSamples[j-1],[b,end]=jointSamples[j]
  return start.map((x,k)=>x+(end[k]-x)*(ms-a)/(b-a))
}
function inverseTool(target,yaw){
  const angles=home.slice()
  const orientation=around(axisZ,yaw)
  for(let n=0;n<18;n++){
    const {pos,q,axes}=kinematics(angles),error=target.clone().sub(pos)
    const delta=orientation.clone().multiply(q.invert())
    const rot=V(delta.x,delta.y,delta.z).multiplyScalar(delta.w<0?-2:2)
    if(error.length()<.02&&rot.length()<.0003)return true
    const cols=axes.map((v,i)=>[...v.clone().cross(pos.clone().sub(links[i+1].position)).toArray(),...v.clone().multiplyScalar(150).toArray()])
    const rhs=[...error.toArray(),...rot.multiplyScalar(150).toArray()]
    const sys=rhs.map((r,i)=>[...rhs.map((_,j)=>cols.reduce((s,c)=>s+c[i]*c[j],i===j?36:0)),r])
    for(let i=0;i<6;i++){
      const div=sys[i][i]
      for(let k=i;k<7;k++)sys[i][k]/=div
      for(let j=0;j<6;j++)if(i!==j){
        const f=sys[j][i]
        for(let k=i;k<7;k++)sys[j][k]-=f*sys[i][k]
      }
    }
    cols.forEach((col,j)=>{
      const step=col.reduce((s,x,i)=>s+x*sys[i][6],0)
      angles[j]=T.MathUtils.clamp(angles[j]+T.MathUtils.clamp(step,-.32,.32),...limits[j])
    })
  }
  return false
}
function armPose(recorded){
  const showArm=cameraView==='arm'&&!picking&&robotReady
  grid.visible=!showArm
  arm.visible=showArm
  if(!showArm)return
  basePlate.position.z=grid.position.z-10
  const height=grid.position.z-30-origin.z
  for(const leg of tableLegs){
    const {foot,shadow}=leg.userData
    leg.visible=foot.visible=shadow.visible=height>0
    leg.position.z=origin.z+10+height/2
    leg.scale.z=Math.max(1,height)
    foot.position.z=origin.z+5
    shadow.position.z=origin.z+1
  }
  armFloor.visible=floor.visible
  if(!recorded&&!inverseTool(gripper.position,gripper.rotation.z)){
    arm.visible=false;grid.visible=true
    $('width').textContent='该目标未解出关节姿态，仅显示夹爪'
    return
  }
  $('width').textContent=recorded?'仿真关节回放 · 50 Hz':'目标姿态预演 · 逆运动学'
}

let cameraView='fit'
function fit(view='fit'){
  if((view==='explode'||view==='arm')&&picking)cancelPick()
  const oldView=cameraView
  cameraView=view
  layerView(view==='explode')
  for(const key of ['fit','detail','explode','front','above','arm'])$(key).classList.toggle('chosen',key===view)
  if(view==='arm'){
    controls.target.set(-185,0,-65)
    camera.position.copy(controls.target).addScaledVector(V(.62,-1.25,.54).normalize(),2080/Math.min(1,camera.aspect))
    controls.update();show(num('scrub'));return
  }
  if(oldView==='arm')show(num('scrub'))
  const near=view==='detail'||picking||exploded
  const d=view==='front'?V(1,0,0):view==='above'?V(.0001,0,1):view==='detail'&&!picking?V(1,-.55,.22):near?V(1,-.65,.42):V(1,-.64,.34)
  const center=near?aim.clone().multiplyScalar(.45):V(aim.x,aim.y,Math.max(0,45+aim.z*.38))
  if(near&&!picking)center.copy(gripper.position)
  if(picking)center.copy(new T.Box3().setFromObject(part,true).getCenter(V()))
  controls.target.copy(center)
  const extent=exploded?Math.max(103,(gap+58)*1.42):near?Math.max(98,radius*1.77):Math.max(218,radius*2.65)
  const distance=extent/(2*Math.tan(camera.fov*deg*.5))*Math.max(1,1.12/camera.aspect)
  camera.position.copy(center).addScaledVector(d.normalize(),distance)
  controls.update();render()
}
function plan(){
  const m=new T.Matrix3().setFromMatrix4(R).transpose().toArray()
  return {version:1,unit:$('unit').value,mass_g:num('mass'),force_N:num('force'),steps:num('steps'),
    contacts_mm:region,...(finish()==='legacy'?{}:{motion:{end:finish(),yaw_deg:yaws}}),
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
  if(pointsList.length<2||yaws.length!==pointsList.length||yaws[0]!==0||yaws.some(v=>!Number.isFinite(v)||Math.abs(v)>120))return '第一点转角为 0，后续转角在 ±120° 内'
  if(finish()==='legacy'&&yaws.some(v=>v!==0))return '转向需选择自定义保持或桌面松开'
  if(finish()!=='legacy'){
    const [t,,,z]=pointsList.at(-1)
    if(pointsList[1][3]<=0||Math.max(...pointsList.map(r=>r[3]))<5)return '先抬升，最高点至少 5 mm'
    if(finish()==='release'&&(z!==0||n-t<500))return '放下时末点 Z 为 0，至少预留 500 ms 松开'
    if(finish()==='hold'&&(z<5||n-t<200))return '保持时末点 Z 至少 5 mm，至少预留 200 ms'
  }
  if(pointsList.length>64)return '轨迹点上限为 64'
  for(const [i,row] of pointsList.entries()){
    if(!row.every(Number.isFinite)||row[0]>n||row[3]<0||row.slice(1).some(v=>Math.abs(v)>100))return '请检查轨迹范围、时间及高度'
    if(!i&&(row[0]<100||row.slice(1).some(v=>v!==0)))return '首点位移应为 0，夹紧时间至少 100 ms'
    if(i){
      const prev=pointsList[i-1],t=row[0]-prev[0]
      if(Math.abs(yaws[i]-yaws[i-1])>.12*t)return '转速上限为 120°/s，请延长时间'
      if(t<10||V().fromArray(row,1).distanceTo(V().fromArray(prev,1))>.35*t)return '轨迹点至少相隔 10 ms，移动速度不超过 350 mm/s'
    }
  }
  return ''
}
function refresh(){
  if(!part)return
  if(picking)cancelPick()
  if(location.hash&&!busy)history.replaceState(null,'',location.pathname+location.search)
  playing=false;frames=[];jointSamples=[];$('links').replaceChildren();$('progress').value=0
  $('scrub').value=0;$('scrub').max=num('steps')||1700
  if([...angle,...xyz].some(id=>!Number.isFinite(num(id)))){
    valid=false;$('run').disabled=true;message('请输入完整的姿态参数','坐标为 mm，旋转为度');return
  }
  center=V(...xyz.map(num));R.makeRotationFromEuler(new T.Euler(...angle.map(k=>num(k)*deg),'XYZ'))
  part.position.copy(center).negate().applyMatrix4(R);part.quaternion.setFromRotationMatrix(R)
  object.position.set(0,0,0);object.quaternion.identity();object.updateMatrixWorld(true)
  const box=new T.Box3().setFromObject(part,true)
  gap=Math.max(-box.min.y,box.max.y)
  const level=-100*box.min.z/(box.max.z-box.min.z)
  $('height').value=level
  $('level').textContent=Number(level.toFixed(1))+'%'
  grid.position.z=box.min.z

  const sceneBox=box.clone()
  for(const w of pointsList.filter(row=>row.every(Number.isFinite))){
    sceneBox.union(box.clone().translate(V().fromArray(w,1)))
  }
  aim=sceneBox.getCenter(V())
  radius=Math.max(44,sceneBox.getSize(V()).length()*.53,gap+27)
  $('width').textContent='夹持净宽 '+(gap*2).toFixed(2)+' mm'
  $('forceRange').value=num('force');sliders()
  mark();sequence()
  const problem=validate();valid=!problem;$('run').disabled=!valid
  message(problem?'方案需要调整':'准备就绪',problem||'预演按理想夹持显示目标。运行后可回放实际姿态与指力。')
  clearGroup(points)
  const vs=pointsList.filter(row=>row.every(Number.isFinite)).map(w=>V().fromArray(w,1))
  for(const [i,v] of vs.entries()){
    const handle=solid(new T.SphereGeometry(i?1.5:.85,16,12),0x8457f3,points,{transparent:true,depthTest:false})
    handle.position.copy(v);handle.renderOrder=3;handle.userData.index=i
  }
  pathLine.geometry.dispose();pathLine.geometry=new T.BufferGeometry().setFromPoints(vs);pathLine.computeLineDistances()
  show(0)
}
function show(ms){
  $('scrub').value=ms;$('clock').textContent=Math.round(ms)+' ms'
  $('mode').textContent=frames.length?'求解回放':'姿态预览'
  $('play').classList.toggle('playing',playing)
  $('play').title=playing?'暂停':frames.length?'回放':'预演'
  $('play').setAttribute('aria-label',$('play').title)
  $('needle').style.left=Math.min(100,100*ms/Math.max(1,Number($('scrub').max)))+'%'
  let phaseIndex=pointsList.findIndex(r=>r[0]>=ms)
  if(phaseIndex<0)phaseIndex=pointsList.length
  const buttons=[...$('sequence').children]
  buttons.forEach((b,i)=>b.classList.toggle('active',i===phaseIndex))
  $('phase').textContent=buttons[phaseIndex]?.textContent||''
  gripper.quaternion.identity()
  const pos=gripper.position
  pos.set(0,0,0);object.position.set(0,0,0);object.quaternion.identity()
  let half=[gap+.15,gap+.15],tool=null
  if(frames.length){
    const f=frames[Math.min(frames.length-1,Math.round(ms/10))]
    pos.fromArray(f[3]);object.position.fromArray(f[1])
    if(jointSamples.length){
      // Sample all views at the same instant as the displayed object and forces.
      tool=kinematics(jointsAt(f[0]))
      gripper.quaternion.copy(tool.q)
    }else gripper.rotation.z=(f[6]||0)*deg
    if(f[7])$('phase').textContent='松开'
    else if(finish()==='release'&&ms>pointsList.at(-1)[0])$('phase').textContent='等待承重'
    const [w,x,y,z]=f[2];object.quaternion.set(x,y,z,w)
    half=f[4].map(q=>Math.max(.1,q-jawZero))
    $('width').textContent='左右指力 '+f[5].map(v=>v.toFixed(2)).join(' / ')+' N'
  } else if(valid){
    $('width').textContent='夹持净宽 '+(gap*2).toFixed(2)+' mm'
    for(let i=1;i<pointsList.length;i++){
      const a=pointsList[i-1],b=pointsList[i]
      if(ms<a[0])break
      const k=Math.min(1,(ms-a[0])/(b[0]-a[0]))
      pos.fromArray(a,1).lerp(V().fromArray(b,1),k)
      gripper.rotation.z=deg*(yaws[i-1]+k*(yaws[i]-yaws[i-1]))
    }
  }
  if(!frames.length&&valid){
    object.position.copy(pos);object.quaternion.copy(gripper.quaternion)
    if(finish()==='release'&&ms>pointsList.at(-1)[0])half.fill(Math.min(40-jawZero,gap+.15+.025*(ms-pointsList.at(-1)[0])))
  }
  // Recorded jaw_mid includes the difference between the two finger travels.
  // In arm view the hand frame comes from FK, so use the raw travels there.
  const fromArm=tool&&cameraView==='arm'
  if(fromArm)pos.copy(tool.pos)
  const mid=(half[0]+half[1])*.5
  jaws.forEach((jaw,i)=>jaw.position.y=(i?1:-1)*(fromArm?half[i]:mid))
  palm.position.y=fromArm?0:(half[0]-half[1])*.5
  contactShadow.position.set(object.position.x,object.position.y,.03)
  contactShadow.material.opacity=Math.max(0,1-object.position.z/15)
  softShadow.position.set(pos.x,pos.y,.02)
  armPose(tool)
  render()
}
function animate(t){
  if(!playing)return
  const ms=Math.max(0,(t-initialTime)*Number($('rate').value))
  if(ms>=+$('scrub').max)playing=false
  show(Math.min(ms,+$('scrub').max))
  if(playing)requestAnimationFrame(animate)
}
$('scrub').oninput=()=>{playing=false;show(num('scrub'))}
$('play').onclick=()=>{
  if(exploded)fit('fit')
  playing=!playing
  initialTime=performance.now()-1/Number($('rate').value)*(num('scrub')>=+$('scrub').max?0:num('scrub'))
  if(playing)requestAnimationFrame(animate);else show(num('scrub'))
}
function cancelPick(){
  single=false;markers.visible=true;anchor=null;picking=false;clearGroup(focus)
  $('hint').textContent='选择相对的两个面，连线将对齐夹爪闭合方向。也可直接编辑坐标。'
  if(region)$('hint').textContent='已保留两个表面点，橙红色连线表示闭合方向。'
  gripper.visible=true;visibleParts();renderer.domElement.style.cursor='';render()
}
$('pick').onclick=()=>{
  if(picking){const wasSingle=single;cancelPick();if(!wasSingle)return fit('detail')}
  refresh();markers.visible=false;picking=true;gripper.visible=false;points.visible=false;pathLine.visible=false
  $('hint').textContent='点击第一处接触面，可旋转到背面选择第二点。';fit('detail')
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
  if(!points.visible||e.button||picking||busy||playing||frames.length)return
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
  if(!picking||busy||!down||e.button||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return
  const ray=pointerRay(e)
  const hit=ray.intersectObject(part)[0]
  if(!hit)return
  if(single){
    const dir=hit.face.normal.clone().transformDirection(part.matrixWorld).negate()
    if(dir.dot(ray.ray.direction)<0)dir.negate()
    const hits=new T.Raycaster(hit.point,dir,.05).intersectObject(part)
    if(!hits.length){$('hint').textContent='未找到对侧，换一个位置或用两点模式。';return}
    choose(hit.point,hits.at(-1).point);return
  }
  if(!anchor){
    anchor=hit.point.clone()
    solid(new T.SphereGeometry(1.1),0xe2444b,focus).position.copy(anchor)
    $('hint').textContent='已选第一点。请旋转视角并点击对侧的第二点。';render();return
  }
  choose(anchor,hit.point)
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
  pointsList=initPath();yaws=[0,0];$('finish').value='legacy';drawInputs();accept(await(await fetch('/example.stl')).arrayBuffer(),'圆柱体.stl')
}
$('file').onchange=e=>loadFile(e.target.files[0])
$('demo').onclick=demo
$('drop').ondragover=e=>e.preventDefault()
$('drop').ondrop=e=>{e.preventDefault();loadFile(e.dataTransfer.files[0])}
$('unit').onchange=create
$('center').onclick=reset
for(const id of [...angle,...xyz,'steps','mass','force','proxy','auto','budget'])$(id).oninput=()=>{
  if([...angle,...xyz].includes(id))region=null
  cancelPick();refresh()
}
for(const id of ['above','front','fit','detail','explode'])$(id).onclick=()=>fit(id)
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
  $('finish').value=p.motion?.end||'legacy'
  pointsList=p.path;yaws=p.motion?.yaw_deg||p.path.map(()=>0);drawInputs();accept(buf,'已载入抓取方案')
  region=p.contacts_mm||null
  xyz.forEach((k,i)=>$(k).value=p.center[i])
  const rot=new T.Matrix4().set(...p.rotation[0],0,...p.rotation[1],0,...p.rotation[2],0,0,0,0,1)
  const euler=new T.Euler().setFromRotationMatrix(rot,'XYZ')
  angle.forEach((k,i)=>$(k).value=euler.toArray()[i]/deg)
  refresh();fit()
}
$('load').onchange=async e=>{
  try{
    const p=JSON.parse(await e.target.files[0].text())
    const vector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite)
    if(p.version!==1||typeof p.stl!=='string'||p.stl.length>28000000||!Array.isArray(p.path)
      ||p.path.length<2||p.path.length>64||p.path.some(row=>!vector(row,4))
      ||!vector(p.center,3)||!Array.isArray(p.rotation)||p.rotation.length!==3||p.rotation.some(r=>!vector(r,3))
      ||(p.contacts_mm&&(!Array.isArray(p.contacts_mm)||p.contacts_mm.length!==2||p.contacts_mm.some(r=>!vector(r,3))))
      ||(p.motion&&(!['hold','release'].includes(p.motion.end)||!vector(p.motion.yaw_deg,p.path.length))))throw Error('无效的方案文件')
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
  $('loadBtn').disabled=$('auto').disabled=$('budget').disabled=yes
  document.querySelector('.import').classList.toggle('disabled',yes)
  $('run').disabled=!yes&&!valid;$('run').classList.toggle('stop',yes)
  $('runLabel').textContent=yes?'停止任务':'运行仿真'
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
      jointSamples=await api(root+'joints.json').catch(()=>[])
      if(['hold','release'].includes(r.score.task))link('动作','motion.json')
      frames=await api(root+'replay.json')
      if(frames.length){
        playing=false;$('scrub').max=frames.at(-1)[0];show(+$('scrub').max)
      }
      $('note').textContent=r.error||('保持窗 '+r.score.holding_window_s.toFixed(3)+' s · 相对滑移 '+(r.score.relative_slip_mm?.toFixed(3)??'—')+' mm · 抬升达标 '+(r.score.lifted?'是':'否')+' · 双指承载且离台 '+(r.score.held?'是':'否'))
    }
    if(['release','hold'].includes(r.score?.task)&&r.score.final_mm){
      const s=r.score
      $('note').textContent=r.error||('抬升 '+s.peak_height_mm.toFixed(1)+' mm · 末点误差 '+s.final_error_mm.toFixed(2)+' mm · 实际转角 '+s.final_yaw_deg.toFixed(1)+'° · '+(s.held?'双指承载':'承载不足')+
        (s.task==='release'?(s.released?' · 已落台松开':' · 放置未通过'):'')+(s.tracked?'':' · 轨迹偏差超限')+(s.settled?'':' · 末段未稳定'))
    }
    if(r.score&&r.fr3_mount!=='v12a')$('note').textContent='历史任务，指端版本与当前 v12A 不匹配，回放仅供参考。 '+$('note').textContent
    showCenters(r.contact);render()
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
$('run').onclick=()=>start(false);$('tune').onclick=()=>{$('gpuPanel').close();start(true)}
const shapes={
 arm:'M3 21h12m-9 0v-4h6v4M8 17l-4-7 3-3 6 10M7 7l8-4 2 4-9 4m9-4 3 3m-4 3 3 3 3-3-3-3z',
 cube:'M12 2 2.8 7v10L12 22l9.2-5V7L12 2ZM3 7l9 5 9-5m-9 5v10M7 4.7l9.4 5',
 chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
 chevron:'m6 9 6 6 6-6',folder:'M3 18V5h6l2 3h9v3M3 19l2-8h17l-2 8z',
 export:'M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5', upload:'M12 15V3m-5 5 5-5 5 5M3 15v5h18v-5',
 layers:'m2 7 10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5',
 focus:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M8 12a4 4 0 1 0 8 0a4 4 0 1 0-8 0',
 expand:'M8 3H3v5M16 3h5v5M3 16v5h5m13-5v5h-5',
 grip:'M3 4h6v3H6v10h3v3H3zM21 4h-6v3h3v10h-3v3h6zM9 12a3 3 0 1 0 6 0a3 3 0 1 0-6 0',
 route:'M6 16a2.5 2.5 0 1 0 .1 0M18 3a2.5 2.5 0 1 0 .1 0M8.5 18.5H16a3.3 3.3 0 0 0 0-6.6H8a3.2 3.2 0 0 1 0-6.4h7.5',
 grid:'M4 4h16v16H4zM4 12h16M12 4v16',plus:'M5 12h14M12 5v14',minus:'M5 12h14',
 reset:'M3 4v6h6M4 10a8.5 8.5 0 1 1 .8 7',close:'M6 6l12 12M6 18 18 6',
 prev:'M5 5v14m13-14L8 12l10 7z',next:'M19 5v14M6 5l10 7-10 7z',
 edit:'M4 20l4-1L20 7l-4-4L4 15l-1 5zM13 6l4 4'
}
function icons(){
  document.querySelectorAll('[data-icon]').forEach(el=>{
    el.insertAdjacentHTML('afterbegin','<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="'+shapes[el.dataset.icon]+'"/></svg>')
  })
  const paths={lift:'M14 22V6m-4 4 4-4 4 4',carry:'M14 22V12Q14 6 20 6h18m-4-4 4 4-4 4',place:'M14 22V8Q14 5 17 5h21q3 0 3 3v14m-4-4 4 4 4-4'}
  document.querySelectorAll('[data-art]').forEach(el=>{
    const x=el.id==='lift'?13:0
    el.insertAdjacentHTML('afterbegin','<svg viewBox="0 0 56 34" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.6" aria-hidden="true"><g transform="translate('+x+' 0)"><path d="'+paths[el.id]+'"/><path fill="#ffad63" stroke="#e78232" stroke-width="1.1" d="m8 24 6-3 6 3v6l-6 3-6-3z"/><path d="m8 24 6 3 6-3m-6 3v5" stroke-width="1" stroke="#fff5e8"/></g>'+(el.id!=='lift'?'<path d="M35 25h12v6H35z" stroke-dasharray="2 3" opacity=".7"/>':'')+'</svg>')
  })
}
icons()
let exploded=false,traceVisible=false
$('arm').onclick=async()=>{
  $('arm').disabled=true
  try{await loadArm();fit('arm')}
  catch(e){message('机械臂加载错误',String(e))}
  finally{$('arm').disabled=false}
}
function sliders(){
  for(const id of ['height','forceRange']){
    const el=$(id)
    el.style.setProperty('--fill',100*(el.value-el.min)/(el.max-el.min)+'%')
  }
}
function visibleParts(){
  const draw=traceVisible&&!picking&&!exploded
  points.visible=pathLine.visible=draw
  $('lines').setAttribute('aria-pressed',String(draw))
  $('layerKey').hidden=!exploded
  $('pickTip').hidden=!picking
  $('help').hidden=picking||exploded
  $('play').disabled=picking
  $('run').disabled=!busy&&(picking||!valid)
  $('single').classList.toggle('chosen',picking&&single)
  $('pick').classList.toggle('chosen',picking&&!single)
  $('slice').classList.toggle('chosen',!picking)
  $('pick').textContent=picking&&!single?'取消选点':'手动两点'
  $('single').textContent=picking&&single?'取消选点':'单点配对'
  if(picking)$('pickText').textContent=$('hint').textContent
  $('gizmo').style.visibility=exploded?'hidden':''
}
function layerView(on){
  exploded=on
  palm.visible=!on
  for(const {jaw,bone,mount,board,gel,film} of layers){
    bone.visible=!on
    mount.position.y=on?-33:0
    board.position.y=on?-21:0
    gel.position.y=on?-11:0
    film.position.y=on?-4:0
  }
  visibleParts()
}
function tab(motion){
  $('actionPane').hidden=!motion;$('graspPane').hidden=motion;$('toActions').hidden=motion
  for(const id of ['actionTab','graspTab']){
    const on=(id==='actionTab')===motion
    $(id).classList.toggle('chosen',on);$(id).setAttribute('aria-pressed',String(on))
  }
  document.querySelector('.scroll').scrollTop=0
  if(picking)cancelPick()
  if(exploded||motion&&cameraView==='arm')fit('detail')
  traceVisible=motion;visibleParts();render()
}
$('actionTab').onclick=$('toActions').onclick=$('edit').onclick=()=>{document.body.classList.remove('focus');$('expand').setAttribute('aria-pressed','false');tab(true)}
$('graspTab').onclick=()=>tab(false)
$('lines').onclick=()=>{
  if(exploded)fit('detail')
  traceVisible=!traceVisible;visibleParts();render()
}
$('meshGrid').onclick=()=>{floor.visible=!floor.visible;armFloor.visible=floor.visible;$('meshGrid').setAttribute('aria-pressed',String(floor.visible));render()}
$('expand').onclick=()=>{
  $('expand').setAttribute('aria-pressed',String(document.body.classList.toggle('focus')))
}
for(const [id,scale] of [['zoomIn',.8],['zoomOut',1.25]])$(id).onclick=()=>{
  camera.position.sub(controls.target).multiplyScalar(scale).add(controls.target)
  controls.update();render()
}
$('resetCamera').onclick=()=>fit(cameraView)
$('loadBtn').onclick=()=>$('load').click()
$('drop').onclick=()=>$('file').click()
$('performance').onclick=()=>$('gpuPanel').showModal()
$('closeGpu').onclick=()=>$('gpuPanel').close()
$('forceRange').oninput=()=>{$('force').value=$('forceRange').value;$('force').dispatchEvent(new Event('input'))}
$('prev').onclick=()=>{playing=false;show([0,...pointsList.map(p=>p[0])].reverse().find(t=>t<num('scrub'))||0)}
$('next').onclick=()=>{playing=false;show(pointsList.find(p=>p[0]>num('scrub'))?.[0]??num('scrub')+($('scrub').max-num('scrub')))}
$('rate').onchange=()=>{if(playing)initialTime=performance.now()-num('scrub')/Number($('rate').value)}
$('cancel').onclick=()=>{cancelPick();fit('detail')}
document.addEventListener('keydown',e=>{
  if($('gpuPanel').open)return
  if(e.key==='Escape'){
    if(picking)return $('cancel').click()
    if(document.body.classList.contains('focus'))return $('expand').click()
    if(exploded)return fit('detail')
  }
  if(e.code==='Space'&&e.target===document.body){e.preventDefault();$('play').click()}
})

async function boot(){
  const previous=location.hash.slice(1)
  const info=await api('/device');$('gpu').textContent=info.gpu.replace('NVIDIA GeForce ','')
  await mountHand()
  await demo()
  $('loading').hidden=true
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
    job=id;history.replaceState(null,'','#'+job);lock(true);await watch()
  }
  const view=new URLSearchParams(location.search).get('view')
  if(view==='arm')$('arm').click()
  else if(['detail','explode'].includes(view))fit(view)
}
boot().catch(e=>{$('loading').textContent='装配加载失败，请刷新重试';message('初始化失败',String(e));console.error(e)})
