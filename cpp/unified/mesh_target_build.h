#pragma once
#include "cpp/contact/mesh_view.cuh"
#include <array>
#include <string>
#include <vector>
namespace tactile { namespace mesh {
struct BuildReport {
 int input_vertices=0,input_faces=0,removed_degenerate=0;
 int repaired_faces=0,reversed_components=0,components=0,max_depth=0;
 double volume_mm3=0,build_ms=0;
};
struct HostMesh {
 std::vector<Vec> vertices;
 std::vector<Triangle> triangles;
 std::vector<Node> nodes;
 std::vector<int> order;
 std::vector<Vec> face_normal,edge_normal,vertex_normal;
 std::vector<int> edge_other_vertex,edge_key,vertex_offsets,vertex_neighbors,face_patch,vertex_flat;
 std::vector<Vec> support_normal;std::vector<double> support_offset;
 int edge_count=0;
 BuildReport report;Vec center{};double radius=0;
 MeshView view()const;
};
// Input is already in target-local mm (mjModel conversion belongs to P2).
// This does NOT parse STL, multiply mesh_scale, or modify the caller's arrays.
HostMesh build_mesh(std::vector<Vec> vertices,std::vector<Triangle> triangles);
} }

