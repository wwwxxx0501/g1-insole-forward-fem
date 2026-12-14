#pragma once
struct Layout {
 int np,nt,nf,nface,order,kind;
 double eta,mu;
 const int *id,*local,*tet,*free_id,*tri,*mat;
 const double *G,*V,*mu_el,*lambda,*X,*weights,*area,*u,*previous,*pose,*previous_pose,*shape;
 double *u_free,*r_el,*e,*J,*rv,*v_energy,*force,*hessian,*scalars,*point,*friction,*normals,*nodal;
 double friction_eps_mm;
 double* anchor_offset;
 int* contact_nodes;
 const int* column_top;
 double yeoh_bulk_MPa{};
 bool moving_box_tangent{},lagged{},accepted_cache{},prune_faces{};
 const double* certified_gaps{};
 bool project_search{},early_lag{},factor_reuse{};
 const int* inactive_faces{};
 double edge_threshold{.001};
 bool guarded_moving{},plane_merit{},chain_candidates{},parallel_chain_roots{},skip_air_points{};
 unsigned* link_masks{};
 bool friction_continuation{};
 double dh_mm{.005},stop_N{1.e-4};
 bool safe_seed{},ccd_search{},fast_witness{},contact_predictor{};
 const int *element_offsets{},*element_corners{},*face_offsets{},*face_corners{};
 int surface_count{};const int *surface_vertices{},*surface_index{};
 float* plane_samples{}; // Unit-area quantities and a compensated reference pose.
 const int *surface_of_free{},*surface_of_block{};
 const float* surface_area{};
 bool plane_direct{},skip_air_writes{},patch_damping{};
 float plane_coupling{1.f};
 float* float_residual{};unsigned long long* feature_bits{};
 // Each face owns a copy of the original quadrature seed and a resolved flag.
 float *force32{},*hessian32{};double* fan_seed_cache{};const double* fan_base{};int fan_nrule{};double fan_edge_band{};bool graph_lag32{};bool fan_float{},feature_float{};float* face_nodal32{};
 int *ccd_face_safe{},*ccd_tet_safe{};bool interval_ccd_roots{};
 bool prism_fbar{}; // Experimental G1 only. Keep six-tet storage and sparsity.
 bool mesh_exact_ipc{},mesh_pure_ipc{},mesh_pure_lag{},mesh_pure_vf_curvature{};
 unsigned long long* ccd_counts{}; // optional per-step device audit
 double experimental_fbar_stab_alpha{};
};

inline double equilibrium_l2_squared(int free_nodes,double stop_N,bool online){
 const double scaled=free_nodes*stop_N*stop_N;
 return online && stop_N>1.e-4 && scaled>.0001?scaled:.0001;
}
