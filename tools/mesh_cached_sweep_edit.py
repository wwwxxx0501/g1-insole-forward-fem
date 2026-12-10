from pathlib import Path
p=Path('cpp/unified/cpp/contact/mesh_context.cuh');s=p.read_text();key='\n} }'
helper="""
// A corresponding-vertex displacement bounds the convex-hull Hausdorff move.
// Return zero on unavailable/nonfinite evidence; caller retains exact fallback.
template<class Point> TM_HD double cached_sweep_lower(const DeviceContext* c,int face,const Point* points,int count=6){
 if(!c||face<0||face>=c->face_count||count!=6)return 0.;
 const FaceCache& b=c->faces[face];
 if(!b.valid||b.overflow||!(b.continuous_lower>0.)||!finite(b.continuous_lower))return 0.;
 double disp=0.,coord=0.;
 for(int i=0;i<6;++i){Vec delta{};
  for(int j=0;j<3;++j){double x=points[i][j],old=b.face[i%3][j];
   if(!finite(x)||!finite(old))return 0.;
   delta[j]=x-old;coord=fmax(coord,fmax(fabs(x),fabs(old)));}
  double d=length(delta);if(!finite(d))return 0.;disp=fmax(disp,d);
 }
 double lower=b.continuous_lower-disp-2048*Epsilon*(1+coord+disp);
 return lower>0.?lower:0.;
}
"""
assert key in s;s=s.replace(key,helper+key);p.write_text(s)
p=Path('cpp/unified/cpp/runtime/ccd_step.cuh');s=p.read_text().replace('#include "../contact/primitives.cuh"','#include "../contact/primitives.cuh"\n#include "../contact/mesh_context.cuh"')
s=s.replace('const V* delta,double t){','const V* delta,double t,int face=-1){',1)
s=s.replace(' for(int j=0;j<3;++j)p[3+j]=plus(p[j],scale(delta[j],t));',''' for(int j=0;j<3;++j)p[3+j]=plus(p[j],scale(delta[j],t));
 if(shape.kind==Mesh && face>=0){
  const auto* c=reinterpret_cast<const mesh::DeviceContext*>(static_cast<unsigned long long>(shape.half));
  if(mesh::cached_sweep_lower(c,face,p)>0.)return true;
 }''',1)
s=s.replace('positive_sweep(shape,p,delta,1.)','positive_sweep(shape,p,delta,1.,f)').replace('positive_sweep(shape,p,delta,t)','positive_sweep(shape,p,delta,t,f)');p.write_text(s)
p=Path('cpp/unified/contact_exact_feature.cu');s=p.read_text();needle=' // The plane distance is affine on the swept hull.'
s=s.replace(needle,''' if(kind==Mesh){
  const auto* c=reinterpret_cast<const mesh::DeviceContext*>(static_cast<unsigned long long>(s.half));
  double proof=mesh::cached_sweep_lower(c,t,points);
  if(proof>0.){lb[t]=proof;return;}
 }
'''+needle);p.write_text(s)
p=Path('apps/fr3_grasp.py');s=p.read_text().replace('online=dict(online,fp32=0,cached_lu=0,compact_features=0)','online=dict(online,fp32=0 if getattr(args,"clean64",False) else 1,cached_lu=0 if getattr(args,"clean64",False) else 1,compact_features=0)');p.write_text(s)
p=Path('adapters/mujoco/unified.cu');s=p.read_text()
s=s.replace('__global__ void mesh_bounds_probe_kernel','extern "C" __global__ void mesh_build_caches(Layout);\n__global__ void mesh_bounds_probe_kernel',1)
s=s.replace(' auto b=hull_mesh(mesh,face,mode>=4?6:3,mode!=0,mode>=2&&mode!=4);double* row=out+8*f;', ''' double cached=mode==5?tactile::mesh::cached_sweep_lower(reinterpret_cast<const tactile::mesh::DeviceContext*>(static_cast<unsigned long long>(a.shape[1])),f,face):0.;
 auto b=cached>0.?Interval{cached,INFINITY,0,true}:hull_mesh(mesh,face,mode>=4?6:3,mode!=0,mode>=2);
 double* row=out+8*f;''')
s=s.replace('row[6]=b.support_exit;row[7]=f;','row[6]=b.support_exit;row[7]=mode>=4?(cached>0.):f;')
s=s.replace(' Layout a=p.a;a.u=p.mem.comm;\n mesh_bounds_probe_kernel', ' Layout a=p.a;a.u=p.mem.comm;\n if(seed_upper==3){mesh_build_caches<<<(a.nface+31)/32,32,0,p.stream>>>(a);return int(cudaGetLastError());}\n mesh_bounds_probe_kernel',1)
p.write_text(s)
p=Path('apps/mesh_bounds_ab.py');s=p.read_text()
s=s.replace('results=[];arrays={}', '''results=[];arrays={};cache_build_ms=None
 if any(k>=4 for k in a.modes):
  with pair.pads[0].stream:
   begin,end=cp.cuda.Event(),cp.cuda.Event();begin.record()
   if lib.mesh_probe_bounds(d._address,0,0,3):raise RuntimeError('cache build')
   end.record();end.synchronize();cache_build_ms=float(cp.cuda.get_elapsed_time(begin,end))''')
s=s.replace("results.append(dict(mode=mode,", "results.append(dict(cache_hits=int(b[:,7].sum()) if mode>=4 else None,mode=mode,")
s=s.replace("report=dict(comparison_modes=", "report=dict(probe_version=2,cache_prebuild_cuda_event_ms=cache_build_ms,comparison_modes=")
s=s.replace("'4':'baseline six-point swept hull','5':'optimized six-point swept hull'", "'4':'same optimized six-point hull without cache reuse','5':'same hull with cached Lipschitz proof or exact fallback'")
p.write_text(s)

