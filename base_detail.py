import numpy as np

def build_vertex_adjacency(tm):
	adjacency = []
	
	for i in range(tm.vertex.shape[0]):
		adjacency.append(set())
		
	for i in range(tm.face.shape[0]):
		i0 = int(tm.face[i][0])
		i1 = int(tm.face[i][1])
		i2 = int(tm.face[i][2])
		
		adjacency[i0].add(i1)
		adjacency[i0].add(i2)
		
		adjacency[i1].add(i0)
		adjacency[i1].add(i2)
		
		adjacency[i2].add(i0)
		adjacency[i2].add(i1)
		
	return adjacency
	
def extract_base_and_detail(tm, boundary_vertices, iterations=30, strength=0.2):
	adjacency = build_vertex_adjacency(tm)
	
	original_vertices = tm.vertex.copy()
	base_vertices = tm.vertex.copy()
	
	boundary = set(boundary_vertices)
	
	for iteration in range(iterations):
		updated_vertices = base_vertices.copy()
		
		for i in range(tm.vertex.shape[0]):
			if i in boundary:
				continue
				
			neighbours = adjacency[i]
			
			if len(neighbours) == 0:
				continue
				
			average = np.zeros(3)
			
			for neighbour in neighbours:
				average += base_vertices[neighbour]
				
			average /= len(neighbours)
			
			updated_vertices[i] = ( base_vertices[i] + (strength * (average - base_vertices[i])) )
			
		base_vertices = updated_vertices
		
	detail_vectors = original_vertices - base_vertices
	
	return base_vertices, detail_vectors


def extract_local_detail(tm, base_vertices, detail_vectors, uv):
	vertex_count = tm.vertex.shape[0]
	
	# store the local coord frame at each vertex
	normals = np.zeros((vertex_count, 3), dtype=np.float64)
	tangent_u = np.zeros((vertex_count, 3), dtype=np.float64)
	
	# calculate the surfaces normals and U tangent directions
	for i in range(tm.face.shape[0]):
		i0 = int(tm.face[i][0])
		i1 = int(tm.face[i][1])
		i2 = int(tm.face[i][2])
		
		p0 = base_vertices[i0]
		p1 = base_vertices[i1]
		p2 = base_vertices[i2]
		
		uv0 = uv[i0]
		uv1 = uv[i1]
		uv2 = uv[i2]
		
		e1 = p1 - p0
		e2 = p2 - p0
		
		normal = np.cross(e1, e2)
		
		du1 = uv1[0] - uv0[0]
		dv1 = uv1[1] - uv0[1]
		
		du2 = uv2[0] - uv0[0]
		dv2 = uv2[1] - uv0[1]
		
		determinant = du1 * dv2 - du2 * dv1
		
		if abs(determinant) < 1e-12:
			continue
			
		# derivative of the surface with respect to U
		face_tangent_u = ( e1 * dv2 - e2 * dv1 ) / determinant
		
		for vertex_index in [i0, i1, i2]:
			normals[vertex_index] += normal
			tangent_u[vertex_index] += face_tangent_u
			
	# normalize the normal and tangent directions
	tangent_v = np.zeros((vertex_count, 3), dtype=np.float64)
	
	for i in range(vertex_count):
		normal_len = np.linalg.norm(normals[i])
		
		if normal_len < 1e-12:
			continue
			
		normals[i] /= normal_len
			
		tangent_u[i] -= ( np.dot(tangent_u[i], normals[i]) * normals[i] )
		tangent_len = np.linalg.norm(tangent_u[i])
		
		if tangent_len < 1e-12:
			continue
			
		tangent_u[i] /= tangent_len
		
		# construct the second tangent direction
		tangent_v[i] = np.cross(normals[i], tangent_u[i])
		tangent_v_len = np.linalg.norm(tangent_v[i])
		
		if tangent_v_len > 1e-12:
			tangent_v[i] /= tangent_v_len
		
	
	# project the original detail vectors into the local frames
	local_detail = np.zeros((vertex_count, 3), dtype=np.float64)
	
	for i in range(vertex_count):
		local_detail[i][0] = np.dot(detail_vectors[i], normals[i])
		local_detail[i][1] = np.dot(detail_vectors[i], tangent_u[i])
		local_detail[i][2] = np.dot(detail_vectors[i], tangent_v[i])
		
	return local_detail, normals, tangent_u, tangent_v
