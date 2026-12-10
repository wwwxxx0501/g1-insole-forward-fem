from pathlib import Path
p=Path('cpp/unified/contact_exact_feature.cu');s=p.read_text()
needle='extern "C" __global__ void mesh_samples_certified(Layout a,const double* frozen){'
start=s.index(' __shared__ FaceCache cached;',s.index(needle));end=s.index(' int base=a.order/PairSlots;',start)
old=s[start:end]
serial=old[old.index('  Vec posed[3]{};'):old.index('\n }\n __syncthreads();')]
serial=serial.replace('  cached=build_face_cache','  auto cached=build_face_cache').replace('  pair_overflow=cached.overflow?1:0;','')
newkernel="""extern "C" __global__ void mesh_build_caches(Layout a){
 using namespace tactile::mesh;
 int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=a.nface)return;
 auto* context=reinterpret_cast<DeviceContext*>(static_cast<unsigned long long>(a.shape[1]));
"""+serial+"""
}
"""
s=s[:start]+''' __shared__ FaceCache cached;__shared__ int pair_total,pair_max,pair_overflow;
 if(!threadIdx.x){
  cached=context->faces[face];pair_total=pair_max=0;
  pair_overflow=cached.overflow?1:0;
 }
 __syncthreads();
'''+s[end:]
s=s.replace(needle,newkernel+needle)
p.write_text(s)
p=Path('cpp/unified/cpp/runtime/assemble.cu');s=p.read_text().replace('extern "C" __global__ void mesh_samples_certified(Layout,const double*);','extern "C" __global__ void mesh_samples_certified(Layout,const double*);\nextern "C" __global__ void mesh_build_caches(Layout);')
s=s.replace('if(a.kind==6)mesh_samples_certified<<<a.nface,128,0,stream>>>(a,frozen);','if(a.kind==6){mesh_build_caches<<<(a.nface+31)/32,32,0,stream>>>(a);mesh_samples_certified<<<a.nface,128,0,stream>>>(a,frozen);}')
p.write_text(s)

