import numpy as np

# based off the LSCM implementation in the geomproc library provided

def lscm(tm, constr_indx, constr_coord):
    m = tm.face.shape[0]
    n = tm.vertex.shape[0]

    A = np.zeros((2*m + 2*len(constr_indx), 2*n), dtype=np.float64)

    for t in range(m):
        i0 = tm.face[t][0]
        i1 = tm.face[t][1]
        i2 = tm.face[t][2]

        v0 = tm.vertex[i0]
        v1 = tm.vertex[i1]
        v2 = tm.vertex[i2]

        vec1 = v1 - v0
        vec2 = v2 - v0

        n1 = np.linalg.norm(vec1)
        n2 = np.linalg.norm(vec2)

        vec1 /= n1
        vec2 /= n2

        cs = np.dot(vec1, vec2)
        sn = np.linalg.norm(np.cross(vec1, vec2))

        A[t, i0] = n2*cs - n1
        A[t, n + i0] = -n2*sn

        A[m + t, i0] = n2*sn
        A[m + t, n + i0] = n2*cs - n1

        A[t, i1] = -n2*cs
        A[t, n + i1] = n2*sn

        A[m + t, i1] = -n2*sn
        A[m + t, n + i1] = -n2*cs

        A[t, i2] = n1
        A[m + t, n + i2] = n1

    constr = np.zeros(2*m + 2*len(constr_indx))

    for i in range(len(constr_indx)):
        constr[2*m + 2*i] = constr_coord[i][0]
        constr[2*m + 2*i + 1] = constr_coord[i][1]

        A[2*m + 2*i, constr_indx[i]] = 1
        A[2*m + 2*i + 1, n + constr_indx[i]] = 1

    sol = np.linalg.lstsq(A, constr, rcond=None)[0]

    uv = np.zeros((n, 2))
    for i in range(n):
        uv[i][0] = sol[i]
        uv[i][1] = sol[n + i]

    return uv
