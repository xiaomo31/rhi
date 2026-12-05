#!/usr/bin/env python3
"""Generate assets/models/advanced_pbr_materials_showcase.glb for M19 verification.

Zero external dependencies (pure Python stdlib).
Showcases all four M19 glTF 2.0 advanced PBR material extensions + SVGF GI & RT Reflections:
  1. KHR_materials_sheen: Royal Burgundy Velvet Sphere (grazing peach-rose microflake rim)
  2. KHR_materials_anisotropy: Brushed Champagne Gold Anisotropic Torus (stretched specular band)
  3. KHR_materials_iridescence: Optical Thin-Film Coated Sphere (Airy spectral rainbow shift)
  4. KHR_materials_volume + transmission: Emerald Thick Glass Sphere & Amber Thick Glass Torus
     (Beer-Lambert colored optical depth absorption + Snell refraction)
  5. Studio Gallery Stage + Cyan/Amber Light Bars (for crisp SVGF GI & Hybrid RT reflection tests)
"""

import json
import math
import os
import struct
import zlib

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT_DIR, "assets", "models", "advanced_pbr_materials_showcase.glb")


def normalize3(x, y, z):
    l = math.sqrt(x * x + y * y + z * z)
    return (x / l, y / l, z / l) if l > 1e-8 else (0.0, 1.0, 0.0)


def quat_from_axis_angle(ax, ay, az, rad):
    ax, ay, az = normalize3(ax, ay, az)
    s, c = math.sin(rad * 0.5), math.cos(rad * 0.5)
    return (ax * s, ay * s, az * s, c)


def build_box(sx, sy, sz, cy=0.0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
    ]
    pos, nrm, uv, idx = [], [], [], []
    uvs4 = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for n, verts in faces:
        base = len(pos)
        for k, (x, y, z) in enumerate(verts):
            pos.append((x, y + cy, z))
            nrm.append(n)
            uv.append(uvs4[k])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return pos, nrm, uv, idx


def build_curved_backdrop(radius=5.0, height=3.8, segs=36, h_segs=8):
    pos, nrm, uv, idx = [], [], [], []
    for iy in range(h_segs + 1):
        v = iy / float(h_segs)
        y = v * height
        for ix in range(segs + 1):
            u = ix / float(segs)
            ang = math.radians(-155.0 + u * 130.0)
            cx, cz = math.cos(ang), math.sin(ang)
            pos.append((cx * radius, y, cz * radius))
            nrm.append((-cx, 0.0, -cz))
            uv.append((u * 2.0, v))
    stride = segs + 1
    for iy in range(h_segs):
        for ix in range(segs):
            a = iy * stride + ix
            b, c, d = a + 1, a + stride, a + stride + 1
            idx.extend([a, b, c, b, d, c])
    return pos, nrm, uv, idx


def build_uv_sphere(radius=0.72, lat_segs=28, lon_segs=40):
    pos, nrm, uv, idx = [], [], [], []
    for iy in range(lat_segs + 1):
        v = iy / float(lat_segs)
        theta = v * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        for ix in range(lon_segs + 1):
            u = ix / float(lon_segs)
            phi = u * math.tau
            cp, sp = math.cos(phi), math.sin(phi)
            nx, ny, nz = st * cp, ct, st * sp
            pos.append((nx * radius, ny * radius, nz * radius))
            nrm.append((nx, ny, nz))
            uv.append((u * 2.0, v))
    stride = lon_segs + 1
    for iy in range(lat_segs):
        for ix in range(lon_segs):
            a = iy * stride + ix
            b, c, d = a + 1, a + stride, a + stride + 1
            idx.extend([a, c, b, b, c, d])
    return pos, nrm, uv, idx


def build_torus(major_r=0.58, minor_r=0.22, major_segs=44, minor_segs=22):
    pos, nrm, uv, idx = [], [], [], []
    for i in range(major_segs + 1):
        u = i / float(major_segs)
        phi = u * math.tau
        cp, sp = math.cos(phi), math.sin(phi)
        for j in range(minor_segs + 1):
            v = j / float(minor_segs)
            theta = v * math.tau
            ct, st = math.cos(theta), math.sin(theta)
            rr = major_r + minor_r * ct
            pos.append((rr * cp, rr * sp, minor_r * st))
            nrm.append(normalize3(ct * cp, ct * sp, st))
            uv.append((u * 3.0, v))
    stride = minor_segs + 1
    for i in range(major_segs):
        for j in range(minor_segs):
            a = i * stride + j
            b, c, d = a + 1, a + stride, a + stride + 1
            idx.extend([a, c, b, b, c, d])
    return pos, nrm, uv, idx


def main():
    bin_buf = bytearray()
    buffer_views = []
    accessors = []

    def append_bytes(data, target=None):
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        offset = len(bin_buf)
        bin_buf.extend(data)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx

    def add_vec_accessor(tuples, comp_type, acc_type, target=None, with_minmax=False):
        fmt = "<" + ("f" * len(tuples[0]))
        raw = bytearray()
        for t in tuples:
            raw.extend(struct.pack(fmt, *t))
        bv = append_bytes(bytes(raw), target)
        acc = {
            "bufferView": bv,
            "componentType": comp_type,
            "count": len(tuples),
            "type": acc_type,
        }
        if with_minmax:
            dim = len(tuples[0])
            acc["min"] = [min(t[k] for t in tuples) for k in range(dim)]
            acc["max"] = [max(t[k] for t in tuples) for k in range(dim)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def add_scalar_accessor(vals, comp_type, target=None, with_minmax=False):
        fmt = "<I" if comp_type == 5125 else "<f"
        raw = bytearray()
        for v in vals:
            raw.extend(struct.pack(fmt, v))
        bv = append_bytes(bytes(raw), target)
        acc = {
            "bufferView": bv,
            "componentType": comp_type,
            "count": len(vals),
            "type": "SCALAR",
        }
        if with_minmax:
            acc["min"] = [min(vals)]
            acc["max"] = [max(vals)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    meshes = []

    def add_mesh(name, geom, mat_idx):
        pos, nrm, uv, indices = geom
        a_pos = add_vec_accessor(pos, 5126, "VEC3", target=34962, with_minmax=True)
        a_nrm = add_vec_accessor(nrm, 5126, "VEC3", target=34962)
        a_uv = add_vec_accessor(uv, 5126, "VEC2", target=34962)
        a_idx = add_scalar_accessor(indices, 5125, target=34963)
        m_idx = len(meshes)
        meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv},
                "indices": a_idx,
                "material": mat_idx,
            }],
        })
        return m_idx

    materials = [
        # 0: Sleek Dark Slate Gallery Floor (high contrast for reflections, GI & velvet)
        {
            "name": "GallerySlateStage",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.22, 0.23, 0.26, 1.0],
                "metallicFactor": 0.08,
                "roughnessFactor": 0.76,
            },
        },
        # 8 (appended below -> use index 8 for soft neutral studio backdrop behind glass!)
        # 1: Royal Burgundy Velvet (KHR_materials_sheen)
        {
            "name": "RoyalVelvetSheen",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.22, 0.03, 0.08, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.84,
            },
            "extensions": {
                "KHR_materials_sheen": {
                    "sheenColorFactor": [0.98, 0.72, 0.88],
                    "sheenRoughnessFactor": 0.42,
                }
            },
        },
        # 2: Brushed Champagne Gold Metal (KHR_materials_anisotropy)
        {
            "name": "BrushedGoldAnisotropy",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.96, 0.76, 0.40, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 0.24,
            },
            "extensions": {
                "KHR_materials_anisotropy": {
                    "anisotropyStrength": 0.92,
                    "anisotropyRotation": 0.35,
                }
            },
        },
        # 3: Thin-Film Optical Coating (KHR_materials_iridescence)
        {
            "name": "OpticalIridescenceSphere",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.42, 0.45, 0.50, 1.0],
                "metallicFactor": 0.92,
                "roughnessFactor": 0.14,
            },
            "extensions": {
                "KHR_materials_iridescence": {
                    "iridescenceFactor": 1.0,
                    "iridescenceIor": 1.42,
                    "iridescenceThicknessMinimum": 220.0,
                    "iridescenceThicknessMaximum": 620.0,
                }
            },
        },
        # 4: Emerald Thick Glass (KHR_materials_transmission + KHR_materials_volume)
        {
            "name": "EmeraldVolumeGlass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.88, 1.0, 0.92, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.05,
            },
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.95},
                "KHR_materials_ior": {"ior": 1.52},
                "KHR_materials_volume": {
                    "thicknessFactor": 2.20,
                    "attenuationDistance": 1.05,
                    "attenuationColor": [0.03, 0.92, 0.32],
                },
            },
        },
        # 5: Amber Thick Glass Torus (transmission + volume + clearcoat)
        {
            "name": "AmberVolumeGlass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 0.96, 0.88, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.06,
            },
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.94},
                "KHR_materials_ior": {"ior": 1.54},
                "KHR_materials_clearcoat": {
                    "clearcoatFactor": 0.85,
                    "clearcoatRoughnessFactor": 0.04,
                },
                "KHR_materials_volume": {
                    "thicknessFactor": 1.65,
                    "attenuationDistance": 1.10,
                    "attenuationColor": [0.96, 0.45, 0.04],
                },
            },
        },
        # 6: Cyan Studio Emissive Light Bar (for GI & Glass Refraction)
        {
            "name": "CyanStudioBar",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.1, 0.8, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.2,
            },
            "emissiveFactor": [0.18, 0.88, 1.0],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 5.5}},
        },
        # 7: Warm Gold Studio Emissive Light Bar
        {
            "name": "AmberStudioBar",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 0.65, 0.2, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.2,
            },
            "emissiveFactor": [1.0, 0.62, 0.18],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 5.5}},
        },
        # 8: Soft Neutral Studio Backdrop Wall (backlights Volume Glass Beer-Lambert absorption)
        {
            "name": "GallerySoftBackdrop",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.76, 0.78, 0.80, 1.0],
                "metallicFactor": 0.02,
                "roughnessFactor": 0.88,
            },
        },
    ]

    m_floor = add_mesh("StageFloor", build_box(9.6, 0.35, 6.2, cy=-0.175), 0)
    m_backdrop = add_mesh("CurvedBackdrop", build_curved_backdrop(), 8)
    m_velvet = add_mesh("VelvetSphere", build_uv_sphere(0.68), 1)
    m_aniso = add_mesh("AnisotropicTorus", build_torus(0.60, 0.23), 2)
    m_irid = add_mesh("IridescentSphere", build_uv_sphere(0.72), 3)
    m_emerald = add_mesh("EmeraldGlassSphere", build_uv_sphere(0.68), 4)
    m_amber = add_mesh("AmberGlassTorus", build_torus(0.56, 0.22), 5)
    m_cyan_bar = add_mesh("CyanLightBar", build_box(0.32, 2.4, 0.32, cy=1.2), 6)
    m_amber_bar = add_mesh("AmberLightBar", build_box(0.32, 2.4, 0.32, cy=1.2), 7)

    nodes = [
        {"name": "Floor", "mesh": m_floor},
        {"name": "Backdrop", "mesh": m_backdrop, "translation": [0.0, 0.0, -0.4]},
        {"name": "VelvetSheenSphere", "mesh": m_velvet, "translation": [-2.75, 0.70, 0.45]},
        {"name": "BrushedAnisoTorus", "mesh": m_aniso, "translation": [-1.35, 0.85, 0.05]},
        {"name": "OpticalIridSphere", "mesh": m_irid, "translation": [0.0, 0.74, 0.70]},
        {"name": "EmeraldVolumeGlassSphere", "mesh": m_emerald, "translation": [1.38, 0.70, 0.18]},
        {"name": "AmberVolumeGlassTorus", "mesh": m_amber, "translation": [2.72, 0.82, 0.45]},
        {"name": "CyanLightBarNode", "mesh": m_cyan_bar, "translation": [-3.4, 0.0, -1.5]},
        {"name": "AmberLightBarNode", "mesh": m_amber_bar, "translation": [3.4, 0.0, -1.5]},
    ]

    # Gentle rotation animation on Anisotropic Torus (node 3) and Amber Glass Torus (node 6)
    times = [0.0, 1.5, 3.0, 4.5, 6.0]
    rots = [quat_from_axis_angle(0.0, 1.0, 0.0, k * math.pi * 0.5) for k in range(5)]
    a_time = add_scalar_accessor(times, 5126, with_minmax=True)
    a_rot = add_vec_accessor(rots, 5126, "VEC4")

    gltf = {
        "asset": {"version": "2.0", "generator": "RHI M19 Advanced PBR Showcase Generator"},
        "extensionsUsed": [
            "KHR_materials_emissive_strength",
            "KHR_materials_clearcoat",
            "KHR_materials_transmission",
            "KHR_materials_ior",
            "KHR_materials_volume",
            "KHR_materials_sheen",
            "KHR_materials_anisotropy",
            "KHR_materials_iridescence",
        ],
        "scene": 0,
        "scenes": [{"name": "AdvancedPbrGallery", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "animations": [{
            "name": "ShowcaseTurntable",
            "samplers": [{"input": a_time, "interpolation": "LINEAR", "output": a_rot}],
            "channels": [
                {"sampler": 0, "target": {"node": 3, "path": "rotation"}},
                {"sampler": 0, "target": {"node": 6, "path": "rotation"}},
            ],
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_buf), 0x004E4942))
        f.write(bin_buf)
    print(f"Generated {OUT_PATH} ({total_len} bytes, {len(materials)} materials, {len(nodes)} nodes)")


if __name__ == "__main__":
    main()
