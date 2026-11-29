"""Local, supported planar regularization of a predicted metric TSDF surface."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _mesh(vertices, faces):
    import open3d as o3d
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.ascontiguousarray(vertices)),
                                     o3d.utility.Vector3iVector(np.ascontiguousarray(faces)))


def _dominant_plane(xyz, norm, candidates, radius, rng, vertical):
    """Seed with a measured sample/normal, score support, then refit by trimmed PCA."""
    ids = np.flatnonzero(candidates)
    if len(ids) < 35:
        return None
    sample = rng.choice(ids, min(len(ids), 5400), replace=False)
    seeds = rng.choice(ids, min(len(ids), 220), replace=False)
    normals = norm[seeds].copy()
    if vertical:
        normals[:, 2] = 0.
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    signs = np.abs(norm[sample] @ normals.T) >= .77
    offsets = np.einsum('ij,ij->i', xyz[seeds], normals)
    supported = (np.abs(xyz[sample] @ normals.T - offsets) < radius) & signs
    winning = np.argmax(supported.sum(axis=0))
    normal, offset = normals[winning], offsets[winning]
    for _ in range(3):
        mask = candidates & (np.abs(xyz @ normal-offset) <= radius) & (np.abs(norm @ normal) >= .73)
        if mask.sum() < 35:
            return None
        points = xyz[mask, :2] if vertical else xyz[mask]
        center = np.median(points, axis=0)
        _, vectors = np.linalg.eigh((points-center).T @ (points-center))
        normal = np.r_[vectors[:, 0], 0.] if vertical else vectors[:, 0]
        offset = np.median(xyz[mask] @ normal)
    p = xyz[mask]
    if len(p) < 35:
        return None
    # Tangential support graph constrains influence to the observed surface footprint.
    tree = cKDTree(p)
    return normal, offset, mask, tree


def regularize_mesh(vertices_world, faces, rig):
    """Return a mesh in the input world frame using predicted vertices, faces and observed-only voxel scale."""
    vertices_world = np.asarray(vertices_world, dtype=np.float64)
    faces = np.asarray(faces)
    voxel = float(rig.voxel_size)
    if vertices_world.ndim != 2 or vertices_world.shape[1] != 3 or not np.isfinite(vertices_world).all():
        raise ValueError("Expected a finite world-coordinate vertex matrix")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
        raise ValueError("Expected an integer triangle index matrix")
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Invalid observed-only voxel length")
    if not len(faces):
        return vertices_world, faces
    if faces.min() < 0 or faces.max() >= len(vertices_world) or faces.max() > np.iinfo(np.int32).max:
        raise ValueError("Triangle index out of range")
    faces = np.asarray(faces, dtype=np.int32)
    origin = vertices_world.mean(axis=0)
    mesh = _mesh(vertices_world-origin, faces)
    labels, counts, areas = mesh.cluster_connected_triangles()
    tiny = (np.asarray(counts) < 12) & (np.asarray(areas) < 4*voxel**2)
    mesh.remove_triangles_by_mask(tiny[np.asarray(labels)])
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        return np.empty((0, 3)), np.empty((0, 3), np.int32)
    # A Taubin pass estimates normals without Laplacian contraction of short walls.
    smooth = mesh.filter_smooth_taubin(number_of_iterations=8)
    smooth.compute_vertex_normals()
    xyz = np.array(smooth.vertices)
    norm = np.array(smooth.vertex_normals)
    faces = np.array(smooth.triangles)
    # Equal weight per occupied spatial cell for plane detection, independent of triangle density.
    _, pool = np.unique(np.floor(xyz/(1.5*voxel)).astype(np.int32), axis=0, return_index=True)
    cloud, c_norm = xyz[pool], norm[pool]
    planes = []
    rng = np.random.default_rng(43219)
    band = 1.7*voxel
    min_support = max(.25, mesh.get_surface_area()*.002)
    for vertical in (True, False):
        candidates = np.abs(c_norm[:, 2]) < .65 if vertical else np.abs(c_norm[:, 2]) >= .55
        for _ in range(32):
            plane = _dominant_plane(cloud, c_norm, candidates, band, rng, vertical)
            if plane is None:
                break
            normal, offset, support, tree = plane
            candidates &= ~support
            if support.sum() * (1.5*voxel)**2 < min_support:
                break
            # Refine disconnected pieces separately: multiple narrow façades at
            # different orientations can spuriously support one infinite plane.
            edges = tree.query_pairs(3.5*voxel, output_type="ndarray")
            h = coo_matrix((np.ones(len(edges)), (edges[:,0],edges[:,1])), shape=(tree.n,tree.n))
            count, components = connected_components(h, directed=False)
            for piece in range(count):
                pts = tree.data[components==piece]
                if len(pts) < 18:
                    continue
                a = pts[:,:2] if vertical else pts
                centered = a-a.mean(axis=0)
                _, vectors = np.linalg.eigh(centered.T@centered)
                local_n = np.r_[vectors[:,0], 0.] if vertical else vectors[:,0]
                if abs(local_n @ normal) < .93:
                    continue
                planes.append((local_n, np.median(pts@local_n), cKDTree(pts)))
    if not planes:
        return xyz+origin, faces
    # Select one supporting plane per face. At a shared roof/wall junction, solve
    # the incident plane equations together so adjoining triangles meet on the edge.
    triangles = xyz[faces]
    centers = triangles.mean(axis=1)
    f_norm = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    f_area = np.linalg.norm(f_norm, axis=1)
    f_norm /= np.maximum(f_area, 1e-12)[:,None]
    cost = np.full(len(faces), np.inf)
    label = np.full(len(faces), -1, np.int32)
    for index,(normal, offset, tree) in enumerate(planes):
        d = centers @ normal - offset
        dot = np.abs(f_norm @ normal)
        ids = np.flatnonzero((np.abs(d) < 3*voxel) & (dot > .4))
        if not len(ids):
            continue
        proj = centers[ids] - d[ids, None]*normal
        nearest = tree.query(proj, workers=1)[0]
        loss = np.abs(d[ids])/voxel + 2.*(1.-dot[ids]) + .15*nearest/voxel
        keep = (nearest <= 4*voxel) & (loss < cost[ids])
        label[ids[keep]] = index
        cost[ids[keep]] = loss[keep]
    gram = np.tile(np.eye(3)*.012, (len(xyz),1,1))
    rhs = np.zeros_like(xyz)
    for index,(normal, offset, tree) in enumerate(planes):
        ids = faces[label==index].ravel()
        support = np.bincount(ids, weights=np.repeat(f_area[label==index],3), minlength=len(xyz))
        ids = np.flatnonzero(support)
        weights = support[ids] / voxel**2
        gram[ids] += weights[:,None,None] * np.outer(normal,normal)
        rhs[ids] += ((offset-xyz[ids] @ normal)*weights)[:,None] * normal
    shift = np.linalg.solve(gram, rhs[:,:,None])[:,:,0]
    length = np.linalg.norm(shift,axis=1)
    shift *= np.minimum(1., 3.*voxel/np.maximum(length,1e-12))[:,None]
    return xyz+shift+origin, faces
