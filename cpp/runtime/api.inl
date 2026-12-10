 static bool same_pose(const Pose& a,const Pose& b){return !std::memcmp(a.pos_m,b.pos_m,sizeof(a.pos_m))&&!std::memcmp(a.mat,b.mat,sizeof(a.mat));}
 static bool same_twist(const Twist& a,const Twist& b){return !std::memcmp(a.linear_mps,b.linear_mps,sizeof(a.linear_mps))&&!std::memcmp(a.angular_radps,b.angular_radps,sizeof(a.angular_radps));}
 static bool same_key(const StepInput& a,const StepInput& b){
  if(a.sim_time_s!=b.sim_time_s||a.dt_s!=b.dt_s||a.num_targets!=b.num_targets||!same_pose(a.pad_pose,b.pad_pose)||!same_twist(a.pad_twist,b.pad_twist))return false;
  for(int i=0;i<a.num_targets;i++){auto& x=a.targets[i];auto& y=b.targets[i];if(x.kind!=y.kind||x.body_id!=y.body_id||x.geom_id!=y.geom_id||x.radius_m!=y.radius_m||x.half_height_m!=y.half_height_m||x.edge_radius_m!=y.edge_radius_m||memcmp(x.half_extents_m,y.half_extents_m,sizeof(x.half_extents_m))||!same_pose(x.pose,y.pose)||!same_twist(x.twist,y.twist))return false;}
  return true;
 }
 std::vector<double> host_vec(const double* dev,int count,double scale)const{std::vector<double> v(count);CK(cudaMemcpyAsync(v.data(),dev,count*sizeof(double),cudaMemcpyDeviceToHost,s));CK(cudaStreamSynchronize(s));for(auto& a:v)a*=scale;return v;}
 void audit(cudaGraph_t g,GraphAuditReport& out)const{
  size_t n=0;CK(cudaGraphGetNodes(g,nullptr,&n));std::vector<cudaGraphNode_t> nodes(n);CK(cudaGraphGetNodes(g,nodes.data(),&n));
  for(auto node:nodes){cudaGraphNodeType type;if(!node)throw std::runtime_error("null graph node"); if(bodies.count(node)){type=cudaGraphNodeTypeConditional;}else CK(cudaGraphNodeGetType(node,&type));out.nodes++;if(type==cudaGraphNodeTypeHost)out.host++;
   if(type==cudaGraphNodeTypeGraph){cudaGraph_t child;CK(cudaGraphChildGraphNodeGetGraph(node,&child));audit(child,out);}
   if(type==cudaGraphNodeTypeConditional){out.conditions++;audit(bodies.at(node),out);}
  }
 }
 public:
 explicit Engine(const SimConfig& c){
  std::ifstream file(c.path);if(!file)throw std::runtime_error(c.path);file>>cfg;
  const json frozen={{"SUPERPANELS",1},{"DET_LU",1},{"CONTACT_PREDICT",4},{"INNER_TOL",.05},{"GRID_MODE","nested"},{"PAIR_J",2},{"WARP_MV",1},{"FAST_WITNESS",1},{"omega",.5},{"tol_N",.0003},{"newton_limit",80},{"ls_limit",20},{"pcg_limit",120}};
  for(auto it=frozen.begin();it!=frozen.end();++it)if(cfg.at(it.key())!=it.value())throw std::invalid_argument("frozen switch "+it.key());
  auto dirpath=std::filesystem::path(c.path).parent_path();
  auto system=cfg.at("unit_system").get<std::string>();if(system!="SI"&&system!="U1")throw std::invalid_argument("unit_system");u=system=="SI"?UnitConstants::SI():UnitConstants::U1();
  arrays=load_npz((dirpath/cfg.at("mesh").get<std::string>()).string());n=3*size("x");np=size("ids");nt=size("ci");tr=size("tri");nft=size("ft");nrule=size("rule");auto col=(int*)arrays.at("colxy").data.data();ncol=1+*std::max_element(col,col+n/3);
  nsum=blocks(std::max({n/3,6*np,nt,tr}));auto v=(double*)arrays.at("vol").data.data();allowance=1e-14*130000*std::accumulate(v,v+6*np,0.)*u.length;
  CK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));mem.owner=s;load_arrays();allocate();CK(cudaStreamSynchronize(s));CK(cudaEventCreate(&profile_a));CK(cudaEventCreate(&profile_b));make_graph();
  int idx=cfg.value("preload_index",0);auto a=(double*)arrays.at("seed"+std::to_string(idx)).data.data();auto back=(double*)arrays.at("seed"+std::to_string(idx-1)).data.data();initial.q_comm_m.assign(a,a+n);initial.prev_delta_m.resize(n);for(int i=0;i<n;i++)initial.prev_delta_m[i]=a[i]-back[i];
  auto& target=initial.prev_targets[0];target.radius_m=cfg.at("radius_m");for(int j=0;j<3;j++)target.pose.pos_m[j]=cfg.at("preload_center_m")[j];target.pose.pos_m[2]-=idx*70e-6;
  initial.prev_num_targets=1;initial.prev_travel_m=70e-6;initial.last_hall_T=cfg.at("hall_zero_T").get<std::vector<double>>();reset();
 }
 ~Engine(){cudaStreamSynchronize(s);cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);for(auto e:ev)cudaEventDestroy(e);cudaEventDestroy(profile_a);cudaEventDestroy(profile_b);cudaFreeHost(host);cudaFreeHost(hostwire);cudaStreamDestroy(s);}
 int n_sensors()const override{return 1;}
 std::vector<double> hall_zero_T()const override{return cfg.at("hall_zero_T").get<std::vector<double>>();}
 GraphAuditReport audit_graph()const override{GraphAuditReport a;audit(graph,a);return a;}
 std::vector<double> export_displacement_m()const override{return host_vec(saved_si?saved_si:saved,n,1.);}
 SessionSnapshot save_snapshot()const override{auto snap=committed;snap.q_comm_m=export_displacement_m();snap.prev_delta_m=host_vec(delta_si?delta_si:delta,n,1.);return snap;}
 void reset()override{load_snapshot(initial);}
 void load_snapshot(const SessionSnapshot& a)override{
  if(inflight||a.q_comm_m.size()!=size_t(n)||a.prev_delta_m.size()!=size_t(n)||a.prev_num_targets!=1)throw std::invalid_argument("invalid snapshot");
  auto copy=[&](double* dst,std::vector<double> src){CK(cudaMemcpyAsync(dst,src.data(),n*sizeof(double),cudaMemcpyHostToDevice,s));CK(cudaStreamSynchronize(s));};
  copy(saved_si?saved_si:saved,a.q_comm_m);copy(delta_si?delta_si:delta,a.prev_delta_m);Frame h{};const auto& pose=a.prev_targets[0].pose;for(int i=0;i<3;i++){for(int j=0;j<3;j++)h.center[i]+=(pose.pos_m[j]-a.prev_pad_pose.pos_m[j])*a.prev_pad_pose.mat[3*j+i]*u.length;}
  h.radius=a.prev_targets[0].radius_m*u.length;h.prevtravel=a.prev_travel_m*u.length;CK(cudaMemcpyAsync(base,&h,sizeof(h),cudaMemcpyHostToDevice,s));CK(cudaStreamSynchronize(s));
  committed=a;committed.q_comm_m.clear();committed.prev_delta_m.clear();ver=a.committed_version;failures=a.cumulative_failures;cached=false;evals=outs=0;output={};
 }
 StepOutput evaluate(const StepInput& in)override{submit_evaluate(in);return wait_evaluate();}
 void submit_evaluate(const StepInput& in)override{
  if(inflight||in.num_targets!=1||in.targets[0].kind!=TargetKind::Sphere||!(in.targets[0].radius_m>0)||!std::isfinite(in.targets[0].radius_m)||(in.eval_mask&kEvalObserver)||!(in.dt_s>0))throw std::invalid_argument("unsupported evaluation");
  start=Clock::now();was_cached=cached&&same_key(in,previous);pending=in;inflight=true;if(!was_cached){evals=outs=0;output={};}
  pure_hit=was_cached&&(in.eval_mask&~evals)==0&&(in.output_mask&~outs)==0;if(pure_hit)return;
  bool want_hall=(in.eval_mask&kEvalHall)!=0;
  CK(cudaEventRecord(ev[0],s));
  if(!was_cached){
   for(int i=0;i<3;i++){hostwire->xyz[i]=0;for(int j=0;j<3;j++)hostwire->xyz[i]+=(in.targets[0].pose.pos_m[j]-in.pad_pose.pos_m[j])*in.pad_pose.mat[3*j+i];}
   hostwire->radius=in.targets[0].radius_m;hostwire->hall=want_hall;CK(cudaMemcpyAsync(wire,hostwire,sizeof(Wire),cudaMemcpyHostToDevice,s));
  }
  CK(cudaEventRecord(ev[1],s));
  if(!was_cached){if(auto dest=std::getenv("TACTILE_DIAGNOSTIC_REPLAY"))profile_frame(dest);else CK(cudaGraphLaunch(exec,s));}else if(want_hall&&!(evals&kEvalHall))hall();
  CK(cudaEventRecord(ev[2],s));CK(cudaMemcpyAsync(host,f,sizeof(Frame),cudaMemcpyDeviceToHost,s));
  auto extra=in.output_mask&~outs;
  if(extra&kOutDisplacement)CK(cudaMemcpyAsync(output_q.data(),q,n*sizeof(double),cudaMemcpyDeviceToHost,s));
  if(extra&(kOutGap|kOutPressure))CK(cudaMemcpyAsync(output_gap.data(),gap,nt*sizeof(double),cudaMemcpyDeviceToHost,s));
  CK(cudaEventRecord(ev[3],s));
 }
 StepOutput wait_evaluate()override{
  if(!inflight)throw std::logic_error("no pending step");inflight=false;
  if(!pure_hit){
   CK(cudaEventSynchronize(ev[3]));auto& d=output.diag;auto& h=*host;int em=pending.eval_mask;uint32_t om=pending.output_mask;
   d.active_contacts=h.contacts;d.cumulative_failures=failures+(!h.good||h.bad);d.ok=h.good&&!h.bad;d.linear_fail=h.bad;d.primary_newton=d.newton_iters=d.factor_count=h.nit;d.krylov_iters=h.kit;d.last_backtracks=h.lastbt;
   d.min_gap_m=h.gap/u.length;d.min_triangle_d_m=h.tri/u.length;d.min_J=h.minj;d.max_node_residual_N=h.eta;d.global_l2_residual_N=h.l2;d.max_penetration_mm=std::max(0.,-d.min_gap_m*1000);
   if(om&kOutWrench){output.num_target_wrenches=1;auto& t=output.target_wrenches[0];t.geom_id=pending.targets[0].geom_id;t.body_id=pending.targets[0].body_id;for(int j=0;j<3;j++){t.force_N[j]=output.force_N[j]=h.force[j];t.torque_Nm[j]=output.torque_Nm[j]=h.torque[j]/u.length;}}
   if((om&kOutHall)&&(em&kEvalHall))output.hall_T.assign(h.hall,h.hall+3);
   if((om&~outs)&kOutDisplacement){output.displacement_mm=output_q;for(auto& v:output.displacement_mm)v*=1000/u.length;}
   if((om&~outs)&kOutGap){output.gap_mm=output_gap;for(auto& v:output.gap_mm)v*=1000/u.length;}
   if((om&~outs)&kOutPressure){output.pressure_MPa.resize(nt);for(int j=0;j<nt;j++){double t=output_gap[j]/u.dhat,y=t-1;output.pressure_MPa[j]=t>0&&t<1?u.gamma*u.dhat*(2*y*log(t)+y*y/t)/u.stress*1e-6:0.;}}
   auto ms=[&](int i,int j){float v;CK(cudaEventElapsedTime(&v,ev[i],ev[j]));return v;};d.gpu_ms=ms(0,3);d.gpu_compute_ms=ms(1,2);d.h2d_ms=ms(0,1);d.d2h_ms=ms(2,3);
   evals|=em;outs|=om;previous=pending;cached=true;
  }
  output.diag.cache_hit=was_cached;output.diag.wall_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();StepOutput ret=output;
  auto mask=pending.output_mask;if(!(mask&kOutHall)||!(pending.eval_mask&kEvalHall))ret.hall_T.clear();if(!(mask&kOutGap))ret.gap_mm.clear();if(!(mask&kOutPressure))ret.pressure_MPa.clear();if(!(mask&kOutDisplacement))ret.displacement_mm.clear();return ret;
 }
 void commit()override{
  if(inflight)throw std::logic_error("evaluation pending");if(!cached)return;cached=false;
  if(!output.diag.ok){committed.cumulative_failures=++failures;return;}
  if(saved_si){transfer_state_units<<<blocks(n),128,0,s>>>(n,q,change,saved_si,delta_si,1./u.length);canonical_travel<<<1,1,0,s>>>(f,u.length);}else{dcopy(saved,q,n);dcopy(delta,change,n);}dcopy(base,f,1);committed.committed_version=++ver;committed.prev_pad_pose=previous.pad_pose;committed.prev_targets[0]=previous.targets[0];committed.prev_travel_m=host->travel/u.length;
  if(evals&kEvalHall){committed.last_hall_T.assign(host->hall,host->hall+3);committed.last_hall_sample_step=ver;}
 }

