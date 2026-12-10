import numpy as np

def resample_detail(source_uv, source_detail, target_uv, detail_scale=1.0):
	target_detail = np.zeros(target_uv.shape[0], dtype=np.float64)
	nearest_vertices = np.zeros(target_uv.shape[0], dtype=np.int32)

	for target_index in range(target_uv.shape[0]):
		point = target_uv[target_index]

		distances = np.linalg.norm(source_uv - point, axis=1)
		nearest_index = np.argmin(distances)

		nearest_vertices[target_index] = nearest_index
		target_detail[target_index] = source_detail[nearest_index] * detail_scale

	print("\n--- Detail Registration ---")
	print("Registered target vertices:", target_uv.shape[0])
	print("Source detail vertices:", source_uv.shape[0])
	print("Detail scale:", detail_scale)
	print("Maximum displacement:", np.max(np.abs(target_detail)))

	return target_detail, nearest_vertices


def align_target_uv(source_uv, target_uv, source_indices, target_indices):
	source_points = np.zeros((3, 2), dtype=np.float64)
	target_points = np.zeros((3, 2), dtype=np.float64)

	for i in range(3):
		source_points[i] = source_uv[source_indices[i]]
		target_points[i] = target_uv[target_indices[i]]

	source_basis = np.column_stack((source_points[1] - source_points[0], source_points[2] - source_points[0]))

	target_basis = np.column_stack((target_points[1] - target_points[0], target_points[2] - target_points[0]))

	determinant = np.linalg.det(target_basis)

	if abs(determinant) < 1e-12:
		raise ValueError("Target correspondence points are collinear")

	transform = source_basis @ np.linalg.inv(target_basis)
	
	print("\n--- UV Alignment Transform ---")
	print("Transformation matrix:")
	print(transform)

	singular_values = np.linalg.svd(transform, compute_uv=False)

	print("Singular values:", singular_values)
	print("Determinant:", np.linalg.det(transform))

	translation = source_points[0] - transform @ target_points[0]

	aligned_uv = np.zeros_like(target_uv)

	for i in range(target_uv.shape[0]):
		aligned_uv[i] = transform @ target_uv[i] + translation

	return aligned_uv


def align_target_uv_similarity(source_uv, target_uv, source_indices, target_indices):
	source_points = np.zeros((3, 2), dtype=np.float64)
	target_points = np.zeros((3, 2), dtype=np.float64)

	for i in range(3):
		source_points[i] = source_uv[source_indices[i]]
		target_points[i] = target_uv[target_indices[i]]

	source_center = np.mean(source_points, axis=0)
	target_center = np.mean(target_points, axis=0)

	source_centered = source_points - source_center
	target_centered = target_points - target_center

	covariance = target_centered.T @ source_centered

	u, singular_values, vt = np.linalg.svd(covariance)

	correction = np.eye(2)

	if np.linalg.det(u @ vt) < 0.0:
		correction[1][1] = -1.0

	rotation = u @ correction @ vt

	scale = np.sum(singular_values * np.diag(correction))
	scale /= np.sum(target_centered ** 2)

	transform = scale * rotation.T
	translation = source_center - transform @ target_center

	aligned_uv = np.zeros_like(target_uv)

	for i in range(target_uv.shape[0]):
		aligned_uv[i] = transform @ target_uv[i] + translation

	print("\n--- Similarity Alignment Transform ---")
	print("Transformation matrix:")
	print(transform)
	print("Scale:", scale)
	print("Determinant:", np.linalg.det(transform))

	return aligned_uv

def displace_target_patch(target_tm, target_detail):
	vertex_normals = np.zeros_like(target_tm.vertex, dtype=np.float64)

	for face in target_tm.face:
		i0 = int(face[0])
		i1 = int(face[1])
		i2 = int(face[2])

		v0 = target_tm.vertex[i0]
		v1 = target_tm.vertex[i1]
		v2 = target_tm.vertex[i2]

		normal = np.cross(v1 - v0, v2 - v0)

		vertex_normals[i0] += normal
		vertex_normals[i1] += normal
		vertex_normals[i2] += normal

	for i in range(vertex_normals.shape[0]):
		length = np.linalg.norm(vertex_normals[i])

		if length < 1e-12:
			raise ValueError("Invalid vertex normal")

		vertex_normals[i] /= length

	displaced_vertices = target_tm.vertex.astype(np.float64).copy()

	for i in range(displaced_vertices.shape[0]):
		displaced_vertices[i] += target_detail[i] * vertex_normals[i]

	return displaced_vertices
