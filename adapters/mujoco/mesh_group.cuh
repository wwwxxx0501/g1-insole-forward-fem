#pragma once
// Included inside the plugin's private namespace. Topology and local mesh
// coordinates are immutable. Each pad owns its own refitted geometry.
namespace multi {
using namespace tactile::mesh;

std::vector<std::string> names(const mjModel* m,int i){
 const char* text=mj_getPluginConfig(m,i,"meshes");
 std::istringstream in(text?text:"");
 std::vector<std::string> list;
 for(std::string key;in>>key;)list.push_back(key);
 return list;
}

__global__ void split_terminal(Layout a,DeviceContext* c,double* w,double* normals){
 int f=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
 if(f>=a.nface)return;
 auto counts=c->pure_counts+3*f;
 if(!counts[0]&&!counts[1]&&!counts[2])return;
 size_t offset=size_t(f)*PureMaxPerFace;
 pure::Keys keys{c->pure_vertices+offset,c->pure_edges+offset,c->pure_fvkeys+offset,
                 counts[0],counts[1],counts[2]};
 keys.edge_area=c->pure_edge_areas+offset;
 Vec rest[3];
 const int* tri=a.tri+3*f;
 for(int k=0;k<3;k++)for(int j=0;j<3;j++)rest[k][j]=a.X[3*tri[k]+j];
 // Reuse the terminal feature keys and exact, unlagged force law. This
 // partition also includes edge mollifier couples and friction moments.
 auto r=pure::evaluate(*c,f,rest,a.area[f],a.dh_mm,a.mu,a.friction_eps_mm,
    a.X,a.previous,a.previous_pose,nullptr,tri,false,false,false,&keys,0,1,1.,b);
 if(!r.valid){atomicAdd(w+6*b,NAN);return;}
 for(int k=0;k<3;k++){
  Vec force{{r.force[3*k],r.force[3*k+1],r.force[3*k+2]}};
  Vec torque=cross(c->faces[f].face[k],force);
  for(int j=0;j<3;j++){
   atomicAdd(w+6*b+j,force[j]);
   atomicAdd(w+6*b+3+j,.001*torque[j]);
  }
 }
 if(!normals)return;
 for(int i=0;i<keys.nv+keys.nfv+3*keys.ne;i++){
  auto t=pure::term(*c,f,rest,keys,i,a.area[f],a.dh_mm);
  if(!t.active||t.owner!=b)continue;
  for(int k=0;k<3;k++)for(int j=0;j<3;j++)
   atomicAdd(normals+b*c->body_stride+3*tri[k]+j,t.fr.bary[k]*t.fr.lambda_lag*t.fr.n_lag[j]);
 }
}

__global__ void advance_springs(Layout a,const double* u,DeviceContext* c,const double* normals){
 int v=(blockIdx.x*blockDim.x+threadIdx.x)*3,b=blockIdx.y;
 if(v>=c->body_stride)return;
 int h=b*c->body_stride+v;
 Vec n{},old{},x{},slip{};
 for(int j=0;j<3;j++){
  n[j]=normals[h+j];
  old[j]=a.X[v+j]+a.previous[v+j]-c->body_anchor[h+j];
  x[j]=a.X[v+j]+u[v+j];
 }
 if(length(n)>0){
  n=unit(n);
  slip=sub(x,map_history(c->motion+12*b,old));
  slip=sub(slip,mul(n,dot(n,slip)));
  slip=mul(slip,fmin(1.,a.friction_eps_mm/fmax(1.e-30,length(slip))));
 }
 for(int j=0;j<3;j++)c->body_anchor[h+j]=slip[j];
}

struct Group {
 std::vector<int> geom,owner;
 std::vector<double> now,last_eval,motion,wrench;
 HostMesh local,frame;
 double *forces=nullptr,*normals=nullptr;
 size_t anchor_size=0;
 bool published=false;
 int size()const{return int(geom.size());}
 HostMesh build(const mjModel* m,int id,int target){
  geom.clear();owner.clear();last_eval.clear();published=false;
  local=HostMesh{};
  local.vertex_offsets.push_back(0);
  int count=int(names(m,id).size());
  if(count<2 || count>24)throw std::invalid_argument("expected 2..24 independent meshes");
  local.nodes.resize(count-1);
  std::vector<int> roots;
  auto append=[](auto& to,const auto& from){to.insert(to.end(),from.begin(),from.end());};
  auto shift=[](auto& to,const auto& from,int base){for(int x:from)to.push_back(x+base);};
  std::set<int> bodies;
  for(const auto& name:names(m,id)){
   int g=mj_name2id(m,mjOBJ_GEOM,name.c_str());
   if(g<0 || m->geom_type[g]!=mjGEOM_MESH || (geom.empty() && g!=target))
    throw std::invalid_argument("meshes must list named mesh geoms, target first");
   int b=m->geom_bodyid[g];
   if(b==0 || !bodies.insert(b).second || m->body_jntnum[b]!=1 ||
      m->jnt_type[m->body_jntadr[b]]!=mjJNT_FREE || !(m->body_mass[b]>0))
    throw std::invalid_argument("each mesh requires its own positive-mass free body");
   if(m->geom_contype[g] || m->geom_conaffinity[g])
    throw std::invalid_argument("disable native contacts for every tactile mesh");
   for(int k=0;k<m->npair;k++)if(m->pair_geom1[k]==g || m->pair_geom2[k]==g)
    throw std::invalid_argument("explicit native contact on tactile mesh");
   auto part=mesh_from_model(m,g);
   // Graft validated BVHs, keeping local vertex coordinates exact. Each
   // topology index has its own base. No cross-body welding or shell repair.
   int v=int(local.vertices.size()),f=int(local.triangles.size()),n=int(local.nodes.size());
   if(f+part.triangles.size()>200000)throw std::invalid_argument("combined triangle limit 200000");
   roots.push_back(n);
   owner.insert(owner.end(),part.vertices.size(),size());
   append(local.vertices,part.vertices);
   append(local.vertex_normal,part.vertex_normal);
   append(local.vertex_flat,part.vertex_flat);
   append(local.edge_normal,part.edge_normal);
   append(local.face_normal,part.face_normal);
   shift(local.edge_other_vertex,part.edge_other_vertex,v);
   shift(local.edge_key,part.edge_key,local.edge_count);
   local.edge_count+=part.edge_count;
   for(size_t j=1;j<part.vertex_offsets.size();j++)
    local.vertex_offsets.push_back(int(local.vertex_neighbors.size())+part.vertex_offsets[j]);
   shift(local.vertex_neighbors,part.vertex_neighbors,v);
   shift(local.face_patch,part.face_patch,f);
   shift(local.order,part.order,f);
   for(auto t:part.triangles){for(auto& j:t.v)j+=v;local.triangles.push_back(t);}
   for(auto node:part.nodes){
    if(node.count)node.first+=f;
    else{node.left+=n;node.right+=n;}
    local.nodes.push_back(node);
   }
   local.report.volume_mm3+=part.report.volume_mm3;
   local.report.build_ms+=part.report.build_ms;
   local.report.max_depth=std::max(local.report.max_depth,part.report.max_depth);
   geom.push_back(g);
  }
  local.report.max_depth+=int(std::ceil(std::log2(count)));
  if(local.report.max_depth>32)throw std::invalid_argument("combined BVH exceeds fixed traversal depth");
  int cursor=0;
  auto join=[&](auto&& self,int first,int end)->int{
   if(end-first==1)return roots[first];
   int node=cursor++,mid=(first+end)/2;
   local.nodes[node].left=self(self,first,mid);
   local.nodes[node].right=self(self,mid,end);
   return node;
  };
  join(join,0,count);
  // Support planes do not remain valid under relative motion.
  frame=local;
  now.resize(12*size());motion.resize(now.size());wrench.resize(6*size());
  return local;
 }
 void bind(ContextOwner& context,int nodes,bool springs){
  auto& c=context.host;
  if(!c.pure_ipc)throw std::invalid_argument("meshes requires Pure IPC");
  c.vertex_body=context.allocate<int>(owner.size());
  cuda_ok(cudaMemcpy(c.vertex_body,owner.data(),sizeof(int)*owner.size(),cudaMemcpyHostToDevice));
  c.motion=context.allocate<double>(motion.size());
  forces=context.allocate<double>(wrench.size());
  c.body_stride=3*nodes;
  if(springs){
   anchor_size=size_t(c.body_stride)*size();
   c.body_anchor=context.allocate<double>(anchor_size);
   normals=context.allocate<double>(anchor_size);
  }
 }
 void refit(ContextOwner& context,const double* prev,cudaStream_t s){
  published=false;
  auto& c=context.host;auto& view=c.mesh;
  for(int b=0;b<size();b++){
   const double *cur=now.data()+12*b,*old=prev+12*b;
   double* r=motion.data()+12*b;
   for(int i=0;i<3;i++){
    r[9+i]=cur[9+i];
    for(int j=0;j<3;j++){
     r[3*i+j]=0;
     for(int k=0;k<3;k++)r[3*i+j]+=cur[3*k+i]*old[3*k+j];
     r[9+i]-=r[3*i+j]*old[9+j];
    }
   }
  }
  auto rotate=[&](Vec x,int b,bool point=false){
   const double* t=now.data()+12*b;
   Vec y{};
   for(int i=0;i<3;i++){
    if(point)y[i]=t[9+i];
    for(int k=0;k<3;k++)y[i]+=t[3*k+i]*x[k];
   }
   return y;
  };
  for(int i=0;i<view.nv;i++){
   frame.vertices[i]=rotate(local.vertices[i],owner[i],true);
   frame.vertex_normal[i]=rotate(local.vertex_normal[i],owner[i]);
  }
  for(int i=0;i<view.nf;i++){
   int b=owner[local.triangles[i].v[0]];
   frame.face_normal[i]=rotate(local.face_normal[i],b);
   for(int j=3*i;j<3*i+3;j++)frame.edge_normal[j]=rotate(local.edge_normal[j],b);
  }
  // build_mesh numbers parents before children. Refit bottom up.
  for(int i=view.nn-1;i>=0;i--){
   auto& node=frame.nodes[i];
   for(int a=0;a<3;a++){
    double lo=INFINITY,hi=-INFINITY;
    if(node.count){
     for(int k=node.first;k<node.first+node.count;k++)
      for(int v:frame.triangles[frame.order[k]].v){
       lo=std::min(lo,frame.vertices[v][a]);hi=std::max(hi,frame.vertices[v][a]);
      }
    }else{
     lo=std::min(frame.nodes[node.left].lo[a],frame.nodes[node.right].lo[a]);
     hi=std::max(frame.nodes[node.left].hi[a],frame.nodes[node.right].hi[a]);
    }
    node.lo[a]=std::nextafter(lo,-INFINITY);node.hi[a]=std::nextafter(hi,INFINITY);
   }
  }
  auto& root=frame.nodes[0];
  view.center=mul(add(root.lo,root.hi),.5);
  view.radius=length(sub(root.hi,root.lo))*.5+1.e-10;
  auto upload=[&](auto* dst,const auto& src){
   cuda_ok(cudaMemcpyAsync((void*)dst,src.data(),src.size()*sizeof(src[0]),cudaMemcpyHostToDevice,s));
  };
  upload(view.vertices,frame.vertices);upload(view.nodes,frame.nodes);
  upload(view.face_normal,frame.face_normal);upload(view.vertex_normal,frame.vertex_normal);
  upload(view.edge_normal,frame.edge_normal);upload(c.motion,motion);
  cuda_ok(cudaMemcpyAsync(context.device,&c,sizeof(c),cudaMemcpyHostToDevice,s));
  cuda_ok(cudaMemsetAsync(c.faces,0,c.face_count*sizeof(FaceCache),s));
  cuda_ok(cudaMemsetAsync(c.prim_hess_valid,0,c.face_count*sizeof(int),s));
  cuda_ok(cudaMemsetAsync(c.prim_fric_count,0,c.face_count*sizeof(int),s));
 }
 void split(Layout a,DeviceContext* c,cudaStream_t s){
  cuda_ok(cudaMemsetAsync(forces,0,wrench.size()*sizeof(double),s));
  if(normals)cuda_ok(cudaMemsetAsync(normals,0,anchor_size*sizeof(double),s));
  split_terminal<<<dim3((a.nface+63)/64,size()),64,0,s>>>(a,c,forces,normals);
  cuda_ok(cudaMemcpyAsync(wrench.data(),forces,wrench.size()*sizeof(double),cudaMemcpyDeviceToHost,s));
 }
 void check(const double* total){
  for(int j=0;j<6;j++){
   double sum=0;for(int b=0;b<size();b++)sum+=wrench[6*b+j];
   if(!std::isfinite(sum-total[j]) || std::abs(sum-total[j])>1.e-8*(1.+std::abs(total[j])))
    throw std::runtime_error("multi-mesh terminal wrench mismatch");
  }
 }
};
}
