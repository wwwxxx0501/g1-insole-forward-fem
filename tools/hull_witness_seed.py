from pathlib import Path
p=Path('cpp/unified/cpp/contact/mesh_bounds.cuh');s=p.read_text()
mark='// GJK interval:'
helper="""// Feasible feature-pair witnesses only seed GJK; support planes still certify.
// Clamp every segment coordinate so its pair stays in the two closed triangles.
TM_HD Vec triangle_pair_witness(const Vec* a,const Vec* b,double& squared){
 Vec direction{};squared=INFINITY;
 for(int i=0;i<3;++i){
  auto q=closest_triangle(a[i],b[0],b[1],b[2]);
  if(q.squared<squared){squared=q.squared;direction=sub(a[i],q.point);}
  q=closest_triangle(b[i],a[0],a[1],a[2]);
  if(q.squared<squared){squared=q.squared;direction=sub(q.point,b[i]);}
 }
 for(int i=0;i<3;++i)for(int j=0;j<3;++j){
  Vec u=sub(a[(i+1)%3],a[i]),v=sub(b[(j+1)%3],b[j]),w=sub(a[i],b[j]);
  double aa=dot(u,u),bb=dot(u,v),cc=dot(v,v),dd=dot(u,w),ee=dot(v,w),den=aa*cc-bb*bb;
  if(!(aa>0&&cc>0))continue;
  double x=den>64*Epsilon*aa*cc?fmin(1.,fmax(0.,(bb*ee-cc*dd)/den)):0.;
  double y=(bb*x+ee)/cc;
  if(y<0){y=0;x=fmin(1.,fmax(0.,-dd/aa));}
  else if(y>1){y=1;x=fmin(1.,fmax(0.,(bb-dd)/aa));}
  Vec delta=sub(add(a[i],mul(u,x)),add(b[j],mul(v,y)));double d=dot(delta,delta);
  if(d<squared){squared=d;direction=delta;}
 }
 return direction;
}
"""
s=s.replace(mark,helper+mark)
s=s.replace('double stop_lower=INFINITY){','double stop_lower=INFINITY,bool feature_seed=false){',1)
s=s.replace('Simplex s;Vec v=sub(hull[0],tri[0]);if(!(length(v)>0))return {0,guard,0,true};','''Simplex s;Vec v=sub(hull[0],tri[0]);
 if(feature_seed&&count==3){double q;Vec seed=triangle_pair_witness(hull,tri,q);
  if(finite(q)&&q>guard*guard){v=seed;out.upper=fmin(out.upper,sqrt(q)+guard);}}
 if(!(length(v)>0))return {0,guard,0,true};''')
s=s.replace('  if(out.lower>=stop_lower){out.upper=INFINITY;break;}','''  if(out.lower>=stop_lower){out.upper=INFINITY;break;}
  if(out.upper-out.lower<=4*guard)break;''')
s=s.replace('tri,96,fmin(out.lower,out.upper));','tri,96,fmin(out.lower,out.upper),true);')
s=s.replace('triangle,96,tighten?fmin(out.lower,out.upper):INFINITY);','triangle,96,tighten?fmin(out.lower,out.upper):INFINITY,tighten);')
p.write_text(s)

