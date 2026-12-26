"""Orthographic visibility, surface colour transfer and silhouette checks for four views."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def fragments(triangles, width, height):
    """Yield covered pixel centers and barycentric coordinates for each triangle."""
    scale = np.array([width, height])
    for i, tri in enumerate(triangles * scale - .5):
        lo = np.maximum(np.ceil(tri.min(0)).astype(int), 0)
        hi = np.minimum(np.floor(tri.max(0)).astype(int), scale - 1)
        if (lo > hi).any():
            continue
        (ax, ay), (bx, by) = tri[1:] - tri[0]
        det = ax*by - ay*bx
        if abs(det) < 1e-9:
            continue
        dx = np.arange(lo[0], hi[0]+1) - tri[0, 0]
        dy = np.arange(lo[1], hi[1]+1)[:, None] - tri[0, 1]
        u = (dx*by - dy*bx)/det
        v = (dy*ax - dx*ay)/det
        y, x = np.nonzero((u >= -1e-6) & (v >= -1e-6) & (u+v <= 1.000001))
        if len(x):
            a, b = u[y, x], v[y, x]
            yield i, y+lo[1], x+lo[0], np.column_stack((1-a-b, a, b))


def depth_maps(models, views, resolution=384):
    """Render both extrema along each axis, including occlusion by other parts."""
    result = []
    for axis, extent in ((0, views.width), (2, views.depth)):
        h = round(resolution / max(1, extent))
        w = max(1, round(h * extent))
        near = np.full((h, w), -np.inf, np.float32)
        far = near.copy()
        for points, faces in models.values():
            uv = np.column_stack((points[:, axis]/extent+.5, 1-points[:, 1]))
            depth = points[faces, 2-axis]
            for i, y, x, weights in fragments(uv[faces], w, h):
                z = weights @ depth[i]
                near[y,x] = np.maximum(near[y,x], z)
                far[y,x] = np.maximum(far[y,x], -z)
        result.append((near, far))
    return (result[0][0], result[1][0][:,::-1], result[0][1][:,::-1], result[1][1])


def overlap(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b)/union) if union else 0.


def scores(depths, views):
    result = {}
    for name, depth, mask in zip(("front","right","back","left"), depths, views.masks):
        source = Image.fromarray(mask).resize(depth.shape[::-1], Image.Resampling.NEAREST)
        result[name] = round(overlap(np.isfinite(depth), np.asarray(source)), 4)
    return result


def camera_weights(points, views, depths):
    """Visibility and angular weights per texel. Ignore hidden cameras when possible."""
    x, y, z, nx, _, nz = points.T
    u = np.column_stack((x/views.width, -z/views.depth, -x/views.width, z/views.depth))+.5
    v = 1-y
    facing = np.maximum(0, np.column_stack((nz, nx, -nz, -nx)))
    # Very horizontal surfaces have no good camera. Avoid amplifying tiny normal errors.
    weight = (facing + .025)**5
    visible = np.zeros_like(weight, dtype=bool)
    for i, (depth, distance) in enumerate(zip(depths, (z, x, -z, -x))):
        h, w = depth.shape
        col = np.clip((u[:,i]*w).astype(int), 0, w-1)
        row = np.clip((v*h).astype(int), 0, h-1)
        nearest = depth[row, col]
        visible[:, i] = np.isfinite(nearest) & (distance >= nearest - 2.5/h)
    usable = visible & (facing > .03)
    weight *= usable | ~usable.any(1, keepdims=True)
    return u, v, weight/weight.sum(1, keepdims=True)


def bake(models, views, depths, size, character=False):
    """Rasterize non-overlapping islands and blend the visible source colors in linear light."""
    texture = np.zeros((size, size, 3), np.uint8)
    used = np.zeros((size, size), bool)
    for name, (points, faces) in models.items():
        chunks = []
        for i, y, x, weights in fragments(points[faces, 6:8], size, size):
            chunks.append((y, x, weights @ points[faces[i], :6]))
        if not chunks:
            raise ValueError(f"No texture coverage for {name}. Increase --size or use --projection direct.")
        rows, cols, surface = [np.concatenate(items) for items in zip(*chunks)]
        for start in range(0, len(rows), 65536):
            sl = slice(start, start+65536)
            u, v, weight = camera_weights(surface[sl], views, depths)
            if character:
                # A profile arm typically obscures the waist. Prefer the two unobstructed
                # views here, tapering off at the hips and shoulders.
                x, y, z = surface[sl,:3].T
                confidence = np.clip(np.minimum(y-.215, .68-y)*50, 0, 1)[:,None]
                front = np.clip(.5+z*28, 0, 1)
                direct = np.column_stack((front, np.zeros_like(y), 1-front, np.zeros_like(y)))
                weight = confidence*direct + (1-confidence)*weight
                belt = (y>.229)&(y<.332)&(np.abs(x)<.211)
                for i in (0,2):
                    u[belt,i] = np.clip(u[belt,i],.285,.715)
            linear = np.zeros((len(v), 3), np.float32)
            for i, source in enumerate(views.images):
                valid = weight[:,i] > 0
                if not valid.any():
                    continue
                h, w = source.shape[:2]
                coords = [v[valid]*h-.5, u[valid,i]*w-.5]
                samples = np.column_stack([ndi.map_coordinates(channel, coords, order=1,
                                           mode="nearest", output=np.float32)
                                           for channel in source.transpose(2,0,1)])
                linear[valid] += weight[valid, i, None] * (samples/255)**2.2
            texture[rows[sl],cols[sl]] = np.rint(np.clip(linear,0,1)**(1/2.2)*255)
        used[rows,cols] = True
    nearest = ndi.distance_transform_edt(~used, return_distances=False, return_indices=True)
    return Image.fromarray(texture[tuple(nearest)]), round(float(used.mean()), 4)
