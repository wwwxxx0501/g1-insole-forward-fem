from pathlib import Path
p=Path('cpp/unified/cpp/contact/mesh_bounds.cuh');s=p.read_text().replace('int count,bool seed_upper=true){','int count,bool seed_upper=true,bool tighten=true){')
s=s.replace('  Vec lo=points[0],hi=lo;','  Vec lo=points[0],hi=lo;int seed_ids[6];int seed_count=0;')
s=s.replace('  if(seed_upper)out.upper=fmin(out.upper,jet.d+guard);','''  if(seed_upper)out.upper=fmin(out.upper,jet.d+guard);
  bool duplicate=false;for(int j=0;j<seed_count;++j)if(seed_ids[j]==jet.triangle)duplicate=true;
  if(!duplicate)seed_ids[seed_count++]=jet.triangle;''')
s=s.replace(' int stack[64],sp=0;stack[sp++]=0;',''' if(tighten)for(int k=0;k<seed_count;++k){
  auto t=m.triangles[seed_ids[k]];Vec tri[3]={m.vertices[t.v[0]],m.vertices[t.v[1]],m.vertices[t.v[2]]};
  auto gap=hull_triangle(points,count,tri);++out.triangles_tested;out.iterations+=gap.iterations;
  if(!gap.valid){out.lower=0;out.valid=false;return out;}
  out.lower=fmin(out.lower,gap.lower);out.upper=fmin(out.upper,gap.upper);
  if(!(out.lower>0))return out;
 }
 int stack[64],sp=0;stack[sp++]=0;''')
s=s.replace('  if(aabb_lower(lo,hi,node)>out.upper)continue;','''  double cutoff=tighten?fmin(out.lower,out.upper):out.upper;
  double node_lower=aabb_lower(lo,hi,node);
  if(tighten?node_lower>=cutoff:node_lower>cutoff)continue;''')
s=s.replace('        auto gap=hull_triangle(points,count,triangle);++out.triangles_tested;','''    if(tighten){
     Node b{};b.lo=b.hi=triangle[0];
     for(int j=1;j<3;++j)for(int a=0;a<3;++a){b.lo[a]=fmin(b.lo[a],triangle[j][a]);b.hi[a]=fmax(b.hi[a],triangle[j][a]);}
     if(aabb_lower(lo,hi,b)>=fmin(out.lower,out.upper))continue;
    }
    auto gap=hull_triangle(points,count,triangle);++out.triangles_tested;''')
s=s.replace('out.upper=fmin(out.upper,gap.upper);\n   }','out.upper=fmin(out.upper,gap.upper);\n    if(tighten && !(out.lower>0))return out;\n   }')
s=s.replace('   stack[sp++]=node.left;stack[sp++]=node.right;','''   if(!tighten){stack[sp++]=node.left;stack[sp++]=node.right;}
   else{
    double left=aabb_lower(lo,hi,m.nodes[node.left]),right=aabb_lower(lo,hi,m.nodes[node.right]);
    cutoff=fmin(out.lower,out.upper);
    if(left<right){if(right<cutoff)stack[sp++]=node.right;if(left<cutoff)stack[sp++]=node.left;}
    else{if(left<cutoff)stack[sp++]=node.left;if(right<cutoff)stack[sp++]=node.right;}
   }''')
p.write_text(s)
p=Path('adapters/mujoco/unified.cu');s=p.read_text().replace('double* out,bool seed_upper){','double* out,int mode){').replace('hull_mesh(mesh,face,3,seed_upper);','hull_mesh(mesh,face,3,mode!=0,mode>=2);').replace('out,seed_upper!=0);','out,seed_upper);');p.write_text(s)
p=Path('apps/mesh_bounds_ab.py');s=p.read_text().replace('for mode in (0,1):','for mode in a.modes:').replace('results.append(dict(upper_seed=bool(mode),','results.append(dict(mode=mode,upper_seed=bool(mode),')
s=s.replace('b,c=arrays.values();changed=', 'b,c=list(arrays.values())[0],list(arrays.values())[-1];changed=')
s=s.replace("max_lower_difference_mm=float(np.max(np.abs(b[:,0]-c[:,0]))),", "old_nonpositive_to_positive=np.flatnonzero((b[:,0]<=0)&(c[:,0]>0)).tolist(),positive_exceeds_old_upper=np.flatnonzero((c[:,0]>0)&(c[:,0]>b[:,1])).tolist(),max_lower_difference_mm=float(np.max(np.abs(b[:,0]-c[:,0]))),")
s=s.replace("p.add_argument('--stl');", "p.add_argument('--stl');p.add_argument('--modes',type=int,nargs='+',default=[0,1]);")
p.write_text(s)

