import numpy as np

def calc_face_areas(tm):
	# calculate the area of every triangular face
	# return numpy array containing one area per face
	
	areas = np.zeros(tm.face.shape[0])
	
	for i in range(tm.face.shape[0]):
		# get the 3 vertex indices of this face
		i0 = tm.face[i][0]
		i1 = tm.face[i][1]
		i2 = tm.face[i][2]

		# retrieve their 3d positions
		v0 = tm.vertex[i0]
		v1 = tm.vertex[i1]
		v2 = tm.vertex[i2]
		
		# calc two edges
		e1 = v1 - v0
		e2 = v2 - v0
		
		# perform cross product to determine the parallelogram area
		parallelogram_area = np.cross(e1, e2)
		
		# the triangular area is half the parallelogram
		areas[i] = 0.5 * np.linalg.norm(parallelogram_area)
		
	return areas
	
def grow_region(tm, incident_faces, target_area, face_areas):
	visited = set()
	region = set()
	queue = []
	
	# initialize the queue with the incident faces for a natural starting position around the selected vertex
	for face_index in incident_faces:
		if face_index not in visited:
			visited.add(face_index)
			queue.append(face_index)
	

	accumulated_area = 0.0
	
	while len(queue) > 0:
		
		# remove next face from queue
		current_face = queue.pop(0)
		region.add(current_face)
		
		# add area to accumulated area
		accumulated_area += face_areas[current_face]
		
		# stop if target area is reached
		if accumulated_area >= target_area:
			break
		
		# else enqueue unvisited neighbouring faces
		for neighbour in tm.fif[current_face]:
			if neighbour not in visited:
				visited.add(neighbour)
				queue.append(neighbour)
		
	return region, accumulated_area
			
