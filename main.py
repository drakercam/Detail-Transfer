import geomproc
import numpy as np

from region_grow import calc_face_areas
from region_grow import grow_region

from visualization import visualize_region

from patch_extraction import extract_patch
from patch_extraction import find_patch_boundary_edges
from patch_extraction import find_patch_boundary_vertices
from patch_extraction import find_farthest_patch_boundary_pair

from parameterization import lscm

from base_detail import extract_base_and_detail
from base_detail import extract_local_detail

from registration import resample_detail
from registration import align_target_uv
from registration import align_target_uv_similarity
from registration import displace_target_patch

# --------------------------------------------------
# Mesh loading
# --------------------------------------------------

def load_meshes():
	source_tm = geomproc.load("meshes/crater.obj")
	target_tm = geomproc.load("meshes/sphere.obj")

	source_tm.compute_connectivity()
	source_tm.compute_vertex_and_face_normals()

	target_tm.compute_connectivity()
	target_tm.compute_vertex_and_face_normals()

	return source_tm, target_tm


# --------------------------------------------------
# Region selection
# --------------------------------------------------

def select_region(tm, vertex_index, target_area):
	face_areas = calc_face_areas(tm)
	total_area = np.sum(face_areas)

	incident_faces = tm.vif[vertex_index]

	region, accumulated_area = grow_region(
		tm,
		incident_faces,
		target_area,
		face_areas
	)

	print("\n--- Region Selection ---")
	print("Selected vertex:", vertex_index)
	print("Incident faces:", incident_faces)
	print("Total surface area:", total_area)
	print("Requested target area:", target_area)
	print("Number of faces:", len(region))
	print("Accumulated area:", accumulated_area)

	return region, accumulated_area, total_area


# --------------------------------------------------
# Patch topology diagnostics
# --------------------------------------------------

def inspect_patch_topology(tm):
	edge_directions = {}

	for i in range(tm.face.shape[0]):
		i0 = int(tm.face[i][0])
		i1 = int(tm.face[i][1])
		i2 = int(tm.face[i][2])

		edges = [(i0, i1), (i1, i2), (i2, i0)]

		for edge in edges:
			a = edge[0]
			b = edge[1]

			key = (min(a, b), max(a, b))

			if key not in edge_directions:
				edge_directions[key] = []

			if a < b:
				edge_directions[key].append(1)
			else:
				edge_directions[key].append(-1)

	inconsistent_edges = 0
	boundary_edge_count = 0
	nonmanifold_edges = 0

	for key, directions in edge_directions.items():
		if len(directions) == 1:
			boundary_edge_count += 1

		elif len(directions) == 2:
			if directions[0] == directions[1]:
				inconsistent_edges += 1

		else:
			nonmanifold_edges += 1

	vertex_count = tm.vertex.shape[0]
	edge_count = len(edge_directions)
	face_count = tm.face.shape[0]

	euler_characteristic = vertex_count - edge_count + face_count

	print("\n--- Patch Topology ---")
	print("Vertices:", vertex_count)
	print("Edges:", edge_count)
	print("Faces:", face_count)
	print("Boundary edges:", boundary_edge_count)
	print("Inconsistent edge orientations:", inconsistent_edges)
	print("Non-manifold edges:", nonmanifold_edges)
	print("Euler characteristic:", euler_characteristic)


# --------------------------------------------------
# Patch boundary diagnostics
# --------------------------------------------------

def inspect_patch_boundary(boundary_edges, boundary_vertices):
	boundary_adjacency = {}

	for edge in boundary_edges:
		a = int(edge[0])
		b = int(edge[1])

		if a not in boundary_adjacency:
			boundary_adjacency[a] = set()

		if b not in boundary_adjacency:
			boundary_adjacency[b] = set()

		boundary_adjacency[a].add(b)
		boundary_adjacency[b].add(a)

	boundary_components = 0
	invalid_boundary_vertices = 0
	visited_boundary = set()

	for vertex in boundary_adjacency:
		if len(boundary_adjacency[vertex]) != 2:
			invalid_boundary_vertices += 1

		if vertex in visited_boundary:
			continue

		boundary_components += 1

		queue = [vertex]
		visited_boundary.add(vertex)

		while len(queue) > 0:
			current = queue.pop(0)

			for neighbor in boundary_adjacency[current]:
				if neighbor not in visited_boundary:
					visited_boundary.add(neighbor)
					queue.append(neighbor)

	print("\n--- Patch Boundary ---")
	print("Boundary components:", boundary_components)
	print("Invalid boundary vertices:", invalid_boundary_vertices)
	print("Boundary edges:", len(boundary_edges))
	print("Boundary vertices:", len(boundary_vertices))


# --------------------------------------------------
# Patch parameterization
# --------------------------------------------------

def parameterize_patch(tm, boundary_vertices):
	constraint_pair = find_farthest_patch_boundary_pair(
		tm,
		boundary_vertices
	)

	constr_indx = [
		constraint_pair[0],
		constraint_pair[1]
	]

	constr_coord = [
		[0.5, 1.0],
		[0.5, 0.0]
	]

	uv = lscm(tm, constr_indx, constr_coord)

	print("\n--- Parameterization ---")
	print("Constraint vertices:", constraint_pair)
	print("First constraint:", uv[constr_indx[0]])
	print("Second constraint:", uv[constr_indx[1]])
	print("UV coordinates:", uv.shape)

	return uv

def validate_parameterization(tm, uv):
	print("\n--- Parameterization Validation ---")

	flipped_triangles = 0
	degenerate_triangles = 0

	for face in tm.face:
		i0 = face[0]
		i1 = face[1]
		i2 = face[2]

		uv0 = uv[i0]
		uv1 = uv[i1]
		uv2 = uv[i2]

		edge1 = uv1 - uv0
		edge2 = uv2 - uv0

		area = edge1[0] * edge2[1] - edge1[1] * edge2[0]

		if abs(area) < 1e-10:
			degenerate_triangles += 1
		elif area < 0.0:
			flipped_triangles += 1

	print("Flipped triangles:", flipped_triangles)
	print("Degenerate triangles:", degenerate_triangles)
	print("Total triangles:", len(tm.face))

# --------------------------------------------------
# Source detail extraction
# --------------------------------------------------

def extract_source_detail(patch_tm, boundary_vertices, uv):
	original_vertices = patch_tm.vertex.copy()

	base_vertices, detail_vectors = extract_base_and_detail(
		patch_tm,
		boundary_vertices
	)

	local_detail, base_normals, tangent_u, tangent_v = extract_local_detail(
		patch_tm,
		base_vertices,
		detail_vectors,
		uv
	)

	print("\n--- Source Detail ---")
	print("Base vertices:", base_vertices.shape)
	print("Detail vectors:", detail_vectors.shape)
	print("Maximum detail displacement:", np.max(np.linalg.norm(detail_vectors, axis=1)))

	print("Local detail:", local_detail.shape)
	print("Maximum normal displacement:", np.max(np.abs(local_detail[:, 0])))
	print("Maximum tangent U displacement:", np.max(np.abs(local_detail[:, 1])))
	print("Maximum tangent V displacement:", np.max(np.abs(local_detail[:, 2])))

	return original_vertices, base_vertices, detail_vectors, local_detail, base_normals, tangent_u, tangent_v


# --------------------------------------------------
# Source detail validation
# --------------------------------------------------

def validate_source_detail(patch_tm, original_vertices, base_vertices, detail_vectors, local_detail, base_normals, tangent_u, tangent_v, uv):
	reconstructed_vertices = base_vertices + detail_vectors

	reconstruction_error = np.max(
		np.linalg.norm(original_vertices - reconstructed_vertices, axis=1)
	)

	reconstructed_detail = np.zeros_like(detail_vectors)

	for i in range(patch_tm.vertex.shape[0]):
		reconstructed_detail[i] = (
			local_detail[i][0] * base_normals[i] +
			local_detail[i][1] * tangent_u[i] +
			local_detail[i][2] * tangent_v[i]
		)

	reconstruction_errors = np.linalg.norm(
		detail_vectors - reconstructed_detail,
		axis=1
	)

	local_error = np.max(reconstruction_errors)
	worst_vertex = np.argmax(reconstruction_errors)

	normal_lengths = np.linalg.norm(base_normals, axis=1)
	tangent_u_lengths = np.linalg.norm(tangent_u, axis=1)
	tangent_v_lengths = np.linalg.norm(tangent_v, axis=1)

	invalid_normals = np.where(normal_lengths < 1e-12)[0]
	invalid_tangent_u = np.where(tangent_u_lengths < 1e-12)[0]
	invalid_tangent_v = np.where(tangent_v_lengths < 1e-12)[0]

	print("\n--- Local Frame Diagnostics ---")
	print("Invalid normals:", len(invalid_normals))
	print("Invalid tangent U:", len(invalid_tangent_u))
	print("Invalid tangent V:", len(invalid_tangent_v))

	print("Normal length range:", np.min(normal_lengths), np.max(normal_lengths))
	print("Tangent U length range:", np.min(tangent_u_lengths), np.max(tangent_u_lengths))
	print("Tangent V length range:", np.min(tangent_v_lengths), np.max(tangent_v_lengths))

	print("\n--- Reconstruction Diagnostics ---")
	print("Geometry reconstruction error:", reconstruction_error)
	print("Local frame reconstruction error:", local_error)
	print("Worst reconstruction vertex:", worst_vertex)
	print("Worst reconstruction error:", reconstruction_errors[worst_vertex])
	print("Original detail:", detail_vectors[worst_vertex])
	print("Reconstructed detail:", reconstructed_detail[worst_vertex])

	flipped = 0
	degenerate = 0

	for i in range(patch_tm.face.shape[0]):
		i0 = patch_tm.face[i][0]
		i1 = patch_tm.face[i][1]
		i2 = patch_tm.face[i][2]

		u0 = uv[i0]
		u1 = uv[i1]
		u2 = uv[i2]

		e1 = u1 - u0
		e2 = u2 - u0

		signed_area = 0.5 * (
			e1[0] * e2[1] -
			e1[1] * e2[0]
		)

		if signed_area < -1e-10:
			flipped += 1
		elif abs(signed_area) <= 1e-10:
			degenerate += 1

	print("\n--- UV Diagnostics ---")
	print("Flipped triangles:", flipped)
	print("Degenerate triangles:", degenerate)
	print("Total triangles:", patch_tm.face.shape[0])

# --------------------------------------------------
# Target patch extraction
# --------------------------------------------------

def extract_target_patch(source_area, source_total_area, target_tm, target_vertex_index):
	target_face_areas = calc_face_areas(target_tm)
	target_total_area = np.sum(target_face_areas)

	source_area_ratio = source_area / source_total_area
	target_area = target_total_area * source_area_ratio

	target_region, target_accumulated_area = grow_region(
		target_tm,
		target_tm.vif[target_vertex_index],
		target_area,
		target_face_areas
	)

	print("\n--- Target Region ---")
	print("Selected vertex:", target_vertex_index)
	print("Total surface area:", target_total_area)
	print("Requested target area:", target_area)
	print("Number of faces:", len(target_region))
	print("Accumulated area:", target_accumulated_area)

	visualize_region(target_tm, target_region)

	target_patch_tm, target_patch_to_mesh = extract_patch(
		target_tm,
		target_region
	)

	print("\n--- Target Patch ---")
	print("Vertices:", target_patch_tm.vertex.shape)
	print("Faces:", target_patch_tm.face.shape)
	print("Vertex mapping:", target_patch_to_mesh.shape)

	return target_patch_tm, target_patch_to_mesh


# --------------------------------------------------
# Source output generation
# --------------------------------------------------

def save_source_outputs(patch_tm, uv, base_vertices, detail_vectors):
	flat_tm = geomproc.mesh()

	flat_tm.vertex = np.zeros((uv.shape[0], 3), dtype=np.single)
	flat_tm.face = patch_tm.face.copy()

	for i in range(uv.shape[0]):
		flat_tm.vertex[i][0] = uv[i][0]
		flat_tm.vertex[i][1] = uv[i][1]
		flat_tm.vertex[i][2] = 0.0

	flat_tm.compute_connectivity()
	flat_tm.compute_vertex_and_face_normals()
	flat_tm.save("output/flattened_patch.obj")

	base_tm = geomproc.mesh()

	base_tm.vertex = base_vertices.astype(np.single)
	base_tm.face = patch_tm.face.copy()

	base_tm.compute_connectivity()
	base_tm.compute_vertex_and_face_normals()
	base_tm.save("output/crater_base.obj")

	detail_scale = 5.0

	detail_tm = geomproc.mesh()

	detail_tm.vertex = (
		base_vertices + detail_scale * detail_vectors
	).astype(np.single)

	detail_tm.face = patch_tm.face.copy()

	detail_tm.compute_connectivity()
	detail_tm.compute_vertex_and_face_normals()
	detail_tm.save("output/crater_detail.obj")
	
def save_flattened_patch(tm, uv, path):
	flattened_tm = geomproc.mesh()

	flattened_tm.vertex = np.zeros(
		(uv.shape[0], 3),
		dtype=np.single
	)

	flattened_tm.face = tm.face.copy()

	for i in range(uv.shape[0]):
		flattened_tm.vertex[i][0] = uv[i][0]
		flattened_tm.vertex[i][1] = uv[i][1]
		flattened_tm.vertex[i][2] = 0.0

	flattened_tm.compute_connectivity()
	flattened_tm.compute_vertex_and_face_normals()
	flattened_tm.save(path)

	print("Saved flattened patch:", path)
	
def inspect_uv_layout(name, uv):
	min_uv = np.min(uv, axis=0)
	max_uv = np.max(uv, axis=0)

	uv_center = (min_uv + max_uv) * 0.5
	uv_extent = max_uv - min_uv

	print("\n---", name, "UV Layout ---")
	print("Minimum:", min_uv)
	print("Maximum:", max_uv)
	print("Center:", uv_center)
	print("Extent:", uv_extent)

# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def main():
	# --------------------------------------------------
	# 1. Load meshes
	# --------------------------------------------------

	source_tm, target_tm = load_meshes()

	source_vertex_index = 4086
	source_target_area = 17500.0
	target_vertex_index = 100
	transfer_scale = 0.5

	# --------------------------------------------------
	# 2. Select and extract source patch
	# --------------------------------------------------

	source_faces, source_accumulated_area, source_total_area = select_region(
		source_tm,
		source_vertex_index,
		source_target_area
	)

	patch_tm, patch_to_target = extract_patch(
		source_tm,
		source_faces
	)

	source_boundary_edges = find_patch_boundary_edges(patch_tm)
	source_boundary_vertices = find_patch_boundary_vertices(source_boundary_edges)

	inspect_patch_topology(patch_tm)
	inspect_patch_boundary(source_boundary_edges, source_boundary_vertices)

	# --------------------------------------------------
	# 3. Parameterize source patch
	# --------------------------------------------------

	source_constraint_pair = find_farthest_patch_boundary_pair(
		patch_tm,
		source_boundary_vertices
	)

	source_uv = parameterize_patch(patch_tm, source_boundary_vertices)

	validate_parameterization(patch_tm, source_uv)
	inspect_uv_layout("Source", source_uv)

	# --------------------------------------------------
	# 4. Extract source detail
	# --------------------------------------------------

	original_vertices, base_vertices, detail_vectors, local_detail, source_normals, source_tangent_u, source_tangent_v = extract_source_detail(
		patch_tm,
		source_boundary_vertices,
		source_uv
	)

	validate_source_detail(
		patch_tm,
		original_vertices,
		base_vertices,
		detail_vectors,
		local_detail,
		source_normals,
		source_tangent_u,
		source_tangent_v,
		source_uv
	)

	save_source_outputs(patch_tm, source_uv, base_vertices, detail_vectors)

	# --------------------------------------------------
	# 5. Select and extract target patch
	# --------------------------------------------------

	target_patch_tm, target_patch_to_mesh = extract_target_patch(
		source_accumulated_area,
		source_total_area,
		target_tm,
		target_vertex_index
	)

	target_boundary_edges = find_patch_boundary_edges(target_patch_tm)
	target_boundary_vertices = find_patch_boundary_vertices(target_boundary_edges)

	inspect_patch_topology(target_patch_tm)
	inspect_patch_boundary(target_boundary_edges, target_boundary_vertices)

	# --------------------------------------------------
	# 6. Parameterize target patch
	# --------------------------------------------------

	target_constraint_pair = find_farthest_patch_boundary_pair(
		target_patch_tm,
		target_boundary_vertices
	)

	target_uv = parameterize_patch(target_patch_tm, target_boundary_vertices)

	validate_parameterization(target_patch_tm, target_uv)
	inspect_uv_layout("Target", target_uv)

	# --------------------------------------------------
	# 7. Establish source/target correspondences
	# --------------------------------------------------

	source_seed_local = np.where(patch_to_target == source_vertex_index)[0]
	target_seed_local = np.where(target_patch_to_mesh == target_vertex_index)[0]

	if len(source_seed_local) != 1:
		raise ValueError("Could not uniquely locate source seed in patch")

	if len(target_seed_local) != 1:
		raise ValueError("Could not uniquely locate target seed in patch")

	source_seed_index = int(source_seed_local[0])
	target_seed_index = int(target_seed_local[0])

	source_correspondences = [
		int(source_constraint_pair[0]),
		int(source_constraint_pair[1]),
		source_seed_index
	]

	target_correspondences = [
		int(target_constraint_pair[0]),
		int(target_constraint_pair[1]),
		target_seed_index
	]

	# --------------------------------------------------
	# 8. Align target UV domain with source UV domain
	# --------------------------------------------------

	aligned_target_uv = align_target_uv_similarity(
		source_uv,
		target_uv,
		source_correspondences,
		target_correspondences
	)

	print("\n--- UV Correspondence Check ---")

	for i in range(3):
		source_index = source_correspondences[i]
		target_index = target_correspondences[i]

		print("Correspondence:", i)
		print("Source UV:", source_uv[source_index])
		print("Target UV:", aligned_target_uv[target_index])
		print("Error:", np.linalg.norm(source_uv[source_index] - aligned_target_uv[target_index]))

	inspect_uv_layout("Aligned Target", aligned_target_uv)
	
	save_flattened_patch(
		target_patch_tm,
		aligned_target_uv,
		"output/aligned_target_patch.obj"
	)

	# --------------------------------------------------
	# 9. Register source detail onto target UV domain
	# --------------------------------------------------

	transferred_detail, nearest_vertices = resample_detail(
		source_uv,
		local_detail[:, 0],
		aligned_target_uv,
		transfer_scale
	)
	
	print("\n--- Nearest Neighbour Diagnostics ---")

	for i in range(len(nearest_vertices)):
		source_index = nearest_vertices[i]
		distance = np.linalg.norm(aligned_target_uv[i] - source_uv[source_index])
		is_boundary = source_index in source_boundary_vertices

		print("Target:", i, "Source:", source_index, "Boundary:", is_boundary, "Distance:", distance, "Displacement:", transferred_detail[i])
	
	print("\n--- Transferred Detail Diagnostics ---")
	print("Minimum:", np.min(transferred_detail))
	print("Maximum:", np.max(transferred_detail))
	print("Mean:", np.mean(transferred_detail))
	print("Standard deviation:", np.std(transferred_detail))
	print("Displacements:", transferred_detail)

	# --------------------------------------------------
	# 10. Displace target patch
	# --------------------------------------------------

	displaced_vertices = displace_target_patch(
		target_patch_tm,
		transferred_detail
	)

	# --------------------------------------------------
	# 11. Save transferred mesh
	# --------------------------------------------------

	result_tm = geomproc.mesh()

	result_tm.vertex = target_tm.vertex.copy()
	result_tm.face = target_tm.face.copy()

	for i in range(target_patch_to_mesh.shape[0]):
		mesh_index = int(target_patch_to_mesh[i])
		result_tm.vertex[mesh_index] = displaced_vertices[i]

	result_tm.compute_connectivity()
	result_tm.compute_vertex_and_face_normals()
	result_tm.save("output/transferred_detail.obj")

	print("\n--- Detail Transfer ---")
	print("Displaced vertices:", len(displaced_vertices))
	print("Saved output/transferred_detail.obj")


if __name__ == "__main__":
	main()
