import numpy as np
import geomproc

def extract_patch(tm, region):
	target_to_patch = {} # map original mesh vertex indices to the patch vertex indices
	
	patch_to_target = [] # map patch vertex indices to original mesh vertex indices
	
	patch_faces = np.zeros((len(region), 3), dtype=np.int_) # create an array to store the extracted faces
	
	face_index = 0

	for original_face_index in sorted(region):
		for j in range(3):
			original_vertex_index = tm.face[original_face_index][j]
			
			if original_vertex_index not in target_to_patch:
				patch_vertex_index = len(patch_to_target)
				
				target_to_patch[original_vertex_index] = patch_vertex_index
				patch_to_target.append(original_vertex_index)
			
			else:
				patch_vertex_index = target_to_patch[original_vertex_index]
			
			# store the remapped vertex index	
			patch_faces[face_index][j] = patch_vertex_index
			
		face_index += 1
		
	patch_tm = geomproc.mesh()
	
	patch_tm.vertex = np.zeros((len(patch_to_target), 3), dtype=np.single)
	
	# copy the original vertex positions
	for i in range(len(patch_to_target)):
		original_vertex_index = patch_to_target[i]
		patch_tm.vertex[i] = tm.vertex[original_vertex_index]
		
	patch_tm.face = patch_faces
	
	patch_tm.compute_connectivity()
	
	return patch_tm, np.array(patch_to_target)
		
		
def find_patch_boundary_edges(tm):
	
	edge_count = {}
	
	for i in range(tm.face.shape[0]):
		i0 = tm.face[i][0]
		i1 = tm.face[i][1]
		i2 = tm.face[i][2]
		
		edges = [
			(i0, i1),
			(i1, i2),
			(i2, i0)
		]
		
		for edge in edges:
			# to ensure key consistency, and ensure shared edges are properly detected
			a = min(edge[0], edge[1])
			b = max(edge[0], edge[1])
			
			key = (a, b)
			
			if key not in edge_count:
				edge_count[key] = 1
			else:
				edge_count[key] += 1
				
	boundary_edges = []
	
	for edge, count in edge_count.items():
		if count == 1:
			boundary_edges.append(edge)
	
	return boundary_edges
	
	
def find_patch_boundary_vertices(boundary_edges):
	boundary_vertices = set()
	
	for edge in boundary_edges:
		boundary_vertices.add(edge[0])
		boundary_vertices.add(edge[1])
		
	return list(boundary_vertices)
	
	
def find_farthest_patch_boundary_pair(tm, boundary_vertices):
    max_distance = 0.0
    best_pair = (boundary_vertices[0], boundary_vertices[1])

    for i in range(len(boundary_vertices)):
        for j in range(i + 1, len(boundary_vertices)):
            v0 = tm.vertex[boundary_vertices[i]]
            v1 = tm.vertex[boundary_vertices[j]]

            distance = np.linalg.norm(v1 - v0)

            if distance > max_distance:
                max_distance = distance
                best_pair = (boundary_vertices[i], boundary_vertices[j])

    return best_pair
