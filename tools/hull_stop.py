from pathlib import Path
p=Path('cpp/unified/cpp/contact/mesh_bounds.cuh');s=p.read_text().replace('int limit=96){','int limit=96,double stop_lower=INFINITY){',1)
s=s.replace(' Simplex s;Vec v=', ' if(out.lower>=stop_lower)return {out.lower,INFINITY,0,true};\n Simplex s;Vec v=',1)
s=s.replace('  out.lower=fmax(out.lower,lower);','  out.lower=fmax(out.lower,lower);\n  if(out.lower>=stop_lower){out.upper=INFINITY;break;}',1)
s=s.replace('hull_triangle(points,count,tri);','hull_triangle(points,count,tri,96,fmin(out.lower,out.upper));')
s=s.replace('hull_triangle(points,count,triangle);','hull_triangle(points,count,triangle,96,tighten?fmin(out.lower,out.upper):INFINITY);')
p.write_text(s)

