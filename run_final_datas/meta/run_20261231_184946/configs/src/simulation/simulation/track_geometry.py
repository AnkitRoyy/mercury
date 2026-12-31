"""Extract ground-truth road triangles from ugvc_track jaiblender.dae and score crossings."""

import math
import os
from typing import Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np


def default_dae_path() -> str:
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(
            get_package_share_directory('simulation'),
            'models', 'ugvc_track', 'meshes', 'jaiblender.dae',
        )
        if os.path.exists(p):
            return p
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(
        os.path.join(here, '..', 'models', 'ugvc_track', 'meshes', 'jaiblender.dae')
    )


class TrackGeometry:
    """
    Exact ground-truth asphalt corridor extracted from Plane.007 in jaiblender.dae.
    Any footprint corner outside the asphalt triangles counts as a lane-boundary crossing
    with exact Euclidean penetration depth to the nearest road triangle edge/interior.
    """

    def __init__(self, dae_path: Optional[str] = None):
        path = dae_path or default_dae_path()
        tree = ET.parse(path)
        self._dae_path = path
        root = tree.getroot()
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}

        node = root.find('.//c:visual_scene/c:node[@name="Plane.007"]', ns)
        if node is None:
            raise RuntimeError(f'Plane.007 not found in {path}')
        m_el = node.find('c:matrix', ns)
        ig = node.find('c:instance_geometry', ns)
        M = np.fromstring(m_el.text, sep=' ').reshape(4, 4)
        gid = ig.attrib['url'].lstrip('#')
        geom = root.find(f'.//c:geometry[@id="{gid}"]', ns)
        pts = np.fromstring(geom.find('.//c:float_array', ns).text, sep=' ').reshape(-1, 3)
        xy = (M @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :2]

        tri_list = []
        for tri_el in geom.findall('.//c:triangles', ns):
            inputs = tri_el.findall('c:input', ns)
            stride = max((int(inp.attrib.get('offset', 0)) for inp in inputs), default=0) + 1
            v_off = 0
            for inp in inputs:
                if inp.attrib.get('semantic') == 'VERTEX':
                    v_off = int(inp.attrib.get('offset', 0))
            p = np.fromstring(tri_el.find('c:p', ns).text, sep=' ', dtype=np.int64)
            vidx = p[v_off::stride].reshape(-1, 3)
            tri_list.append(xy[vidx])

        self.tris = np.vstack(tri_list).astype(np.float64)  # (N, 3, 2)
        self.tri_min = self.tris.min(axis=1)  # (N, 2)
        self.tri_max = self.tris.max(axis=1)  # (N, 2)

        # Unique edges for fast outside distance computation
        e01 = self.tris[:, [0, 1], :]
        e12 = self.tris[:, [1, 2], :]
        e20 = self.tris[:, [2, 0], :]
        self.edges = np.vstack([e01, e12, e20])  # (3N, 2, 2)
        self.edge_min = self.edges.min(axis=1)
        self.edge_max = self.edges.max(axis=1)

        # 2D spatial hash bins (2.0 m cells) so point lookups only inspect local triangles/edges
        self._cell = 2.0
        self._tri_bins = {}
        for i in range(len(self.tris)):
            cx0 = int(math.floor(self.tri_min[i, 0] / self._cell))
            cx1 = int(math.floor(self.tri_max[i, 0] / self._cell))
            cy0 = int(math.floor(self.tri_min[i, 1] / self._cell))
            cy1 = int(math.floor(self.tri_max[i, 1] / self._cell))
            for bx in range(cx0, cx1 + 1):
                for by in range(cy0, cy1 + 1):
                    self._tri_bins.setdefault((bx, by), []).append(i)
        self._tri_bins = {k: np.asarray(v, dtype=np.int64) for k, v in self._tri_bins.items()}

        self._edge_bins = {}
        for i in range(len(self.edges)):
            cx0 = int(math.floor(self.edge_min[i, 0] / self._cell))
            cx1 = int(math.floor(self.edge_max[i, 0] / self._cell))
            cy0 = int(math.floor(self.edge_min[i, 1] / self._cell))
            cy1 = int(math.floor(self.edge_max[i, 1] / self._cell))
            for bx in range(cx0, cx1 + 1):
                for by in range(cy0, cy1 + 1):
                    self._edge_bins.setdefault((bx, by), []).append(i)
        self._edge_bins = {k: np.asarray(v, dtype=np.int64) for k, v in self._edge_bins.items()}

    @staticmethod
    def _point_in_tris(px: float, py: float, tris: np.ndarray) -> bool:
        a = tris[:, 0, :]
        b = tris[:, 1, :]
        c = tris[:, 2, :]
        v0x = c[:, 0] - a[:, 0]
        v0y = c[:, 1] - a[:, 1]
        v1x = b[:, 0] - a[:, 0]
        v1y = b[:, 1] - a[:, 1]
        v2x = px - a[:, 0]
        v2y = py - a[:, 1]
        d00 = v0x * v0x + v0y * v0y
        d01 = v0x * v1x + v0y * v1y
        d02 = v0x * v2x + v0y * v2y
        d11 = v1x * v1x + v1y * v1y
        d12 = v1x * v2x + v1y * v2y
        denom = d00 * d11 - d01 * d01
        valid = np.abs(denom) > 1e-12
        inv = np.zeros_like(denom)
        inv[valid] = 1.0 / denom[valid]
        u = (d11 * d02 - d01 * d12) * inv
        v = (d00 * d12 - d01 * d02) * inv
        eps = -1e-4
        return bool(np.any(valid & (u >= eps) & (v >= eps) & (u + v <= 1.0 - 2.0 * eps)))

    def point_outside_depth(self, px: float, py: float, pad: float = 2.0) -> float:
        bx = int(math.floor(px / self._cell))
        by = int(math.floor(py / self._cell))
        cand_t = self._tri_bins.get((bx, by))
        if cand_t is not None and self._point_in_tris(px, py, self.tris[cand_t]):
            return 0.0
        # Check neighboring bins if near bin edge or outside
        cand_e_list = []
        for dx_b in (-1, 0, 1):
            for dy_b in (-1, 0, 1):
                arr = self._edge_bins.get((bx + dx_b, by + dy_b))
                if arr is not None:
                    cand_e_list.append(arr)
        if cand_e_list:
            es = self.edges[np.unique(np.concatenate(cand_e_list))]
            a = es[:, 0, :]
            b = es[:, 1, :]
            vx = b[:, 0] - a[:, 0]
            vy = b[:, 1] - a[:, 1]
            denom = vx * vx + vy * vy
            t = np.zeros_like(denom)
            nz = denom > 1e-12
            t[nz] = np.clip(
                ((px - a[nz, 0]) * vx[nz] + (py - a[nz, 1]) * vy[nz]) / denom[nz],
                0.0, 1.0,
            )
            dx = px - (a[:, 0] + t * vx)
            dy = py - (a[:, 1] + t * vy)
            return float(np.sqrt((dx * dx + dy * dy).min()))
        # Fallback if far from track
        a = self.edges[:, 0, :]
        b = self.edges[:, 1, :]
        vx = b[:, 0] - a[:, 0]
        vy = b[:, 1] - a[:, 1]
        denom = vx * vx + vy * vy
        t = np.zeros_like(denom)
        nz = denom > 1e-12
        t[nz] = np.clip(((px - a[nz, 0]) * vx[nz] + (py - a[nz, 1]) * vy[nz]) / denom[nz], 0.0, 1.0)
        dx = px - (a[:, 0] + t * vx)
        dy = py - (a[:, 1] + t * vy)
        return float(np.sqrt((dx * dx + dy * dy).min()))

    def footprint_corners(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        front_m: float = 0.275,
        rear_m: float = 0.310,
        half_w_m: float = 0.300,
    ) -> np.ndarray:
        c, s = math.cos(ryaw), math.sin(ryaw)
        local = np.array([
            [front_m, half_w_m],
            [front_m, -half_w_m],
            [-rear_m, -half_w_m],
            [-rear_m, half_w_m],
        ], dtype=np.float64)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        return (local @ R.T) + np.array([rx, ry], dtype=np.float64)

    def crossing_depth(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        front_m: float = 0.275,
        rear_m: float = 0.310,
        half_w_m: float = 0.300,
    ) -> Tuple[bool, float]:
        corners = self.footprint_corners(rx, ry, ryaw, front_m, rear_m, half_w_m)
        max_pen = 0.0
        for cx, cy in corners:
            d = self.point_outside_depth(float(cx), float(cy))
            if d > max_pen:
                max_pen = d
        return (max_pen > 0.0), float(max_pen)

    def stripe_segments(self, max_edge_len_m: float = 0.45):
        """Extract painted white stripe line segments (Plane.008 & Plane.009) from jaiblender.dae."""
        tree = ET.parse(self._dae_path)
        root = tree.getroot()
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        segs = []
        max_l2 = max_edge_len_m * max_edge_len_m
        for name in ('Plane.008', 'Plane.009'):
            node = root.find(f'.//c:visual_scene/c:node[@name="{name}"]', ns)
            if node is None:
                continue
            m_el = node.find('c:matrix', ns)
            ig = node.find('c:instance_geometry', ns)
            if m_el is None or ig is None:
                continue
            M = np.fromstring(m_el.text, sep=' ').reshape(4, 4)
            gid = ig.attrib['url'].lstrip('#')
            geom = root.find(f'.//c:geometry[@id="{gid}"]', ns)
            pts = np.fromstring(geom.find('.//c:float_array', ns).text, sep=' ').reshape(-1, 3)
            xy = (M @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :2]
            seen = set()
            for tri_el in geom.findall('.//c:triangles', ns):
                inputs = tri_el.findall('c:input', ns)
                stride = max((int(i.attrib.get('offset', 0)) for i in inputs), default=0) + 1
                v_off = 0
                for inp in inputs:
                    if inp.attrib.get('semantic') == 'VERTEX':
                        v_off = int(inp.attrib.get('offset', 0))
                p = np.fromstring(tri_el.find('c:p', ns).text, sep=' ', dtype=np.int64)
                vidx = p[v_off::stride].reshape(-1, 3)
                for a, b, c in vidx:
                    for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                        key = (u, v) if u < v else (v, u)
                        if key in seen:
                            continue
                        seen.add(key)
                        dx = xy[u, 0] - xy[v, 0]
                        dy = xy[u, 1] - xy[v, 1]
                        if dx * dx + dy * dy <= max_l2:
                            segs.append((float(xy[u, 0]), float(xy[u, 1]), float(xy[v, 0]), float(xy[v, 1])))
        return segs

    def _ensure_stripe_cache(self):
        if hasattr(self, '_stripe_a'):
            return
        segs = self.stripe_segments()
        arr = np.asarray(segs, dtype=np.float64) if segs else np.zeros((0, 4), dtype=np.float64)
        self._stripe_a = arr[:, :2]
        self._stripe_b = arr[:, 2:]
        v = self._stripe_b - self._stripe_a
        self._stripe_v = v
        self._stripe_len2 = np.sum(v * v, axis=1)

    def dist_to_stripes(self, px: float, py: float) -> float:
        """Exact Euclidean distance from (px, py) to nearest GT painted white stripe segment."""
        self._ensure_stripe_cache()
        if len(self._stripe_a) == 0:
            return float('inf')
        wx = px - self._stripe_a[:, 0]
        wy = py - self._stripe_a[:, 1]
        t = np.zeros_like(self._stripe_len2)
        nz = self._stripe_len2 > 1e-12
        t[nz] = np.clip((wx[nz] * self._stripe_v[nz, 0] + wy[nz] * self._stripe_v[nz, 1]) / self._stripe_len2[nz], 0.0, 1.0)
        dx = px - (self._stripe_a[:, 0] + t * self._stripe_v[:, 0])
        dy = py - (self._stripe_a[:, 1] + t * self._stripe_v[:, 1])
        return float(np.sqrt(np.min(dx * dx + dy * dy)))
