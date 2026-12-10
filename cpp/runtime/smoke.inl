// Executed only by the offline regression entry point. Uses the production device buffers.
 json smoke(const std::filesystem::path& fixtures){
  json results;bool passed=true;
  for(std::string name:{"preload","small","compressed","impact"}){
   auto ref=load_npz((fixtures/(cfg["head"].get<std::string>()+"_"+name+".npz")).string());
   auto compare=[&](std::string key,auto* device,double limit){
    using T=std::remove_pointer_t<decltype(device)>;const auto& a=ref.at(key);int count=a.data.size()/sizeof(T);std::vector<T> obs(count);CK(cudaMemcpyAsync(obs.data(),device,a.data.size(),cudaMemcpyDeviceToHost,s));CK(cudaStreamSynchronize(s));
    auto gold=(T*)a.data.data();double err=0,norm=0;for(int j=0;j<count;j++){err+=std::pow(double(obs[j])-gold[j],2);norm+=std::pow(double(gold[j]),2);}
    double rel=std::sqrt(err/std::max(norm,1e-300));results[name][key]={{"relative",rel},{"absolute",sqrt(err)},{"limit",limit}};passed&=std::isfinite(rel)&&(limit<0||rel<=limit);
   };
   Frame h{};std::copy(initial.prev_targets[0].pose.pos_m,initial.prev_targets[0].pose.pos_m+3,h.center);if(name=="impact")h.center[2]-=570e-6;h.radius=initial.prev_targets[0].radius_m;h.accept=1;
   CK(cudaMemcpyAsync(f,&h,sizeof(h),cudaMemcpyHostToDevice,s));CK(cudaMemcpyAsync(q,ref.at("q").data.data(),n*8,cudaMemcpyHostToDevice,s));
   zero(force,nt*3);witness_el<<<blocks(8*np),128,0,s>>>(np,I("ids"),I("loc"),D("grad"),D("vol"),D("mu"),D("lam"),q,tet_res,energy,jac,1);
   auto assemble=[&]{gather_residual<<<blocks(n),128,0,s>>>(n,I("tetresptr"),I("tetresidx"),I("gresptr"),I("gresidx"),tet_res,force,D("bary"),r);};assemble();
   compare("r",r,1e-9);compare("energy",energy,name=="small"?-1:1e-6);compare("jac",jac,1e-9);
   tangent();auto& l=level[0];auto gather=[&](std::string k,float* data,bool add){int count=size(k+"keys");gather_blocks<<<blocks(9*count),128,0,s>>>(count,I(k+"keys"),I(k+"ptr"),I(k+"index"),data,l.K,add);};
   zero(l.K,9*l.nk);gather("elastic",partial_el,false);compare("K",l.K,1e-5);
   if(name=="preload"||name=="impact"){
    zero(tet_res,np*72);sphere_ipc<double,false><<<blocks(nt),128,0,s>>>(nt,I("ci"),I("cslot"),D("cx"),D("bary"),D("weights"),q,f->center,r,nullptr,ce,gap,force,&f->radius,u,1);assemble();
    compare("cforce",force,1e-9);compare("cenergy",ce,1e-9);compare("cr",r,1e-9);zero(l.K,l.nk*9);gather("contact",partial_contact,false);compare("cK",l.K,1e-5);
    hall();CK(cudaMemcpyAsync(host,f,sizeof(Frame),cudaMemcpyDeviceToHost,s));CK(cudaStreamSynchronize(s));auto gold=(float*)ref.at("hall").data.data();double err=0,norm=0;for(int i=0;i<3;i++){err+=pow(host->hall[i]-gold[i],2);norm+=pow(gold[i],2);}results[name]["hall_relative"]=sqrt(err/norm);passed&=sqrt(err/norm)<=1e-6;
   }
   if(name=="preload"){
    tangent();factor();CK(cudaMemcpyAsync(b,ref.at("rhs").data.data(),4*n,cudaMemcpyHostToDevice,s));zero(x,n);dcopy(res,b,n);pre(0,res,p);dot(res,p,b,0);Linear l0;
    for(int j=0;j<=120;j++){CK(cudaMemcpyAsync(&l0,lin,sizeof(l0),cudaMemcpyDeviceToHost,s));CK(cudaStreamSynchronize(s));if(!l0.live)break;pcg_iter();}
    pcg_end();CK(cudaMemcpyAsync(&l0,lin,sizeof(l0),cudaMemcpyDeviceToHost,s));CK(cudaStreamSynchronize(s));int gold=*(int*)ref.at("mg_iters").data.data();
    results[name]["MG"]={{"iterations",l0.it},{"ref_iterations",gold},{"true_residual",l0.rel},{"ref_residual",*(double*)ref.at("mg_rel").data.data()}};passed&=!l0.bad&&std::abs(gold-l0.it)<=1&&l0.rel<=.001;
   }
  }
  results["passed"]=passed;return results;
 }

