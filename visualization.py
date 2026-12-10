import numpy as np
import geomproc

def visualize_region(tm, region):
	visual_tm = geomproc.mesh()
	visual_tm.vertex = tm.vertex.copy()
	visual_tm.face = tm.face.copy()
	
	colors = np.zeros((tm.vertex.shape[0], 3))
	
	for i in range(tm.vertex.shape[0]):
		colors[i] = [0.6, 0.6, 0.6]
		
	# the selected faces colour vertices are set to red
	for face_index in region:
		for j in range(3):
			vertex_index = tm.face[face_index][j]
			
			colors[vertex_index] = [1.0, 0.0, 0.0]
	
	visual_tm.vcolor = colors
	
	# save the coloured mesh
	wo = geomproc.write_options()
	wo.write_vertex_colors = True
	visual_tm.save("output/bunny_region.obj", wo)
