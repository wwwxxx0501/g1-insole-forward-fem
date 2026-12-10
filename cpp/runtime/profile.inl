 // Separate, explicitly requested diagnostic run. Never selected by the timed executable protocol.
 void profile_frame(const char* path){
  json sums=json::object(),trace=json::array();auto measured=[&](const std::string& name,auto fn){
   CK(cudaEventRecord(profile_a,s));fn();CK(cudaEventRecord(profile_b,s));CK(cudaEventSynchronize(profile_b));
   float t;CK(cudaEventElapsedTime(&t,profile_a,profile_b));sums[name]=sums.value(name,0.)+t;
  };
  auto fetch=[&](auto* device){using T=std::remove_pointer_t<decltype(device)>;T h;CK(cudaMemcpyAsync(&h,device,sizeof(h),cudaMemcpyDeviceToHost,s));CK(cudaStreamSynchronize(s));return h;};
  measured("init",[&]{init();});
  for(;;){
   measured("witness",[&]{witness();});auto frame=fetch(f);trace.push_back({{"nit",frame.nit},{"eta_N",frame.eta},{"min_J",frame.minj},{"energy",frame.energy},{"alpha",frame.alpha},{"backtracks",frame.lastbt}});
   if(!frame.live)break;
   measured("J",[&]{elastic_j();});measured("contactJ",[&]{contact_j();});measured("factor",[&]{factor();});
   measured("solve",[&]{pcg_start();});while(fetch(&lin->live))measured("solve",[&]{pcg_iter();});measured("solve",[&]{pcg_end();});
   measured("search",[&]{search_start();});while(fetch(&f->again))measured("search",[&]{search_trial();});measured("search",[&]{ls_end<<<1,1,0,s>>>(f);});
  }
  if(hostwire->hall)measured("hall",[&]{hall();});measured("pack",[&]{displacement_change<<<blocks(n),128,0,s>>>(n,q,saved,change);});
  std::ofstream(path,std::ios::app)<<json({{"center_z_m",hostwire->xyz[2]},{"parts_ms",sums},{"trace",trace}}).dump()<<"\n";
 }

