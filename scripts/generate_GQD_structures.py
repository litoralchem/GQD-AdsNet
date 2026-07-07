import math
import os
import sys
import numpy as np
from collections import deque

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from config import N, OUTDIR

#ENUMERATE

NEIGH_DIRS = [(+1, 0), (+1, -1), (0, -1), (-1, 0), (-1, +1), (0, +1)]

def neighbors(q, r):
    for dq, dr in NEIGH_DIRS:
        yield q + dq, r + dr

def axial_to_cube(q, r):
    return (q, -q-r, r)

def cube_to_axial(c):
    return (c[0], c[2])

def rotate_cube_60(c):
    x,y,z = c
    return (-z, -x, -y)

def reflect_cube(c):
    x,y,z = c
    return (x,z,y)

def all_symmetries(coords):
    cubes = [axial_to_cube(q,r) for q,r in coords]
    syms = []

    cur = cubes
    for _ in range(6):
        syms.append([cube_to_axial(c) for c in cur])
        cur = [rotate_cube_60(c) for c in cur]

    cur = [reflect_cube(c) for c in cubes]
    for _ in range(6):
        syms.append([cube_to_axial(c) for c in cur])
        cur = [rotate_cube_60(c) for c in cur]

    return syms

def normalize(coords):
    minq = min(q for q,r in coords)
    minr = min(r for q,r in coords)
    return tuple(sorted((q-minq, r-minr) for q,r in coords))

def canonical_form(coords):
    best = None
    for sym in all_symmetries(coords):
        norm = normalize(sym)
        if best is None or norm < best:
            best = norm
    return best

def enumerate_polyhexes(n):
    start = frozenset({(0,0)})
    queue = deque([start])
    visited = {start}
    results = set()

    while queue:
        s = queue.popleft()

        if len(s) == n:
            results.add(canonical_form(s))
            continue

        for cell in s:
            for nb in neighbors(*cell):
                if nb in s:
                    continue
                new = frozenset(set(s)|{nb})
                if new not in visited:
                    visited.add(new)
                    queue.append(new)

    return sorted(results)


#COMPACTNESS METRICS

def shared_edges(poly):
    s = set(poly)
    count = 0
    for cell in poly:
        for nb in neighbors(*cell):
            if nb in s:
                count += 1
    return count // 2

def perimeter(poly):
    n = len(poly)
    eint = shared_edges(poly)
    return 6*n - 2*eint

def compactness_Q(poly):
    P = perimeter(poly)
    n = len(poly)
    return n / (P*P)

def max_linear_chain(poly):
    s = set(poly)
    directions = [(1,0),(0,1),(1,-1)]

    def chain_len(start, direction):
        q,r = start
        dq,dr = direction
        length = 1

        nq,nr = q+dq, r+dr
        while (nq,nr) in s:
            length += 1
            nq += dq
            nr += dr

        nq,nr = q-dq, r-dr
        while (nq,nr) in s:
            length += 1
            nq -= dq
            nr -= dr

        return length

    maxlen = 1
    for cell in poly:
        for d in directions:
            maxlen = max(maxlen, chain_len(cell,d))

    return maxlen

def compact_score(poly):
    Q = compactness_Q(poly)
    eint = shared_edges(poly)
    chain = max_linear_chain(poly)

    return (5.0*Q + 0.5*eint - 2.0*chain)

def filter_compact(polys, top_fraction=0.3):
    scored = [(compact_score(p), p) for p in polys]
    scored.sort(reverse=True)
    k = max(1, int(len(scored)*top_fraction))
    return [p for _,p in scored[:k]]

#MOLECULAR GEOMETRY

A_CC = 1.42
A_CH = 1.09
A_LATT = A_CC * np.sqrt(3)

def axial_to_xy(q, r):
    x = A_LATT * (q + r*0.5)
    y = A_LATT * (r*np.sqrt(3)/2)
    return x,y

def hex_vertices(q,r):
    cx,cy = axial_to_xy(q,r)
    verts = []
    for k in range(6):
        ang = np.pi/6 + k*np.pi/3
        verts.append((cx + A_CC*np.cos(ang),
                      cy + A_CC*np.sin(ang)))
    return verts

def build_molecule(cells):

    vertex_dict = {}
    for q,r in cells:
        for v in hex_vertices(q,r):
            key = (round(v[0],4), round(v[1],4))
            vertex_dict[key] = v

    C = list(vertex_dict.values())
    C_arr = np.array(C)

    neighbors_list = [[] for _ in C]
    for i in range(len(C)):
        for j in range(i+1,len(C)):
            if np.linalg.norm(C_arr[i]-C_arr[j]) < 1.55:
                neighbors_list[i].append(j)
                neighbors_list[j].append(i)

    H = []
    for i,(cx,cy) in enumerate(C):

        if len(neighbors_list[i]) == 3:
            continue

        vx,vy = 0,0
        for j in neighbors_list[i]:
            nx,ny = C_arr[j]
            vx += nx-cx
            vy += ny-cy

        norm = np.hypot(vx,vy)
        if norm < 1e-6:
            continue

        vx,vy = -vx/norm, -vy/norm
        H.append((cx + A_CH*vx, cy + A_CH*vy))

    return C,H

#CONTCAR

def write_contcar(C,H,path,vac=15):

    coords = C+H
    arr = np.array(coords)

    xmin,xmax = arr[:,0].min(), arr[:,0].max()
    ymin,ymax = arr[:,1].min(), arr[:,1].max()

    cx,cy = (xmin+xmax)/2,(ymin+ymax)/2

    Lx = (xmax-xmin)+vac
    Ly = (ymax-ymin)+vac
    Lz = vac

    ox,oy = Lx/2,Ly/2

    with open(path,"w") as f:
        f.write("PAH\n1.0\n")
        f.write(f"{Lx} 0 0\n0 {Ly} 0\n0 0 {Lz}\n")
        f.write("C H\n")
        f.write(f"{len(C)} {len(H)}\nCartesian\n")

        for x,y in C:
            f.write(f"{x-cx+ox} {y-cy+oy} 0\n")

        for x,y in H:
            f.write(f"{x-cx+ox} {y-cy+oy} 0\n")

#PIPELINE

def generate_all(n, outdir="out", compact=True, frac=0.3):

    shapes = enumerate_polyhexes(n)
    print("Total:", len(shapes))

    if compact:
        shapes = filter_compact(shapes, frac)
        print("Compacts:", len(shapes))

    os.makedirs(outdir, exist_ok=True)

    for i,shape in enumerate(shapes):

        C,H = build_molecule(shape)
        path = f"{outdir}/pah_{n}_{i}.CONTCAR"

        write_contcar(C,H,path)

        print(f"{i+1}/{len(shapes)}  C={len(C)} H={len(H)}")

    return shapes

if __name__ == "__main__":
    generate_all(
        n=N,
        outdir=OUTDIR,
        compact=True,
        frac=1
    )
