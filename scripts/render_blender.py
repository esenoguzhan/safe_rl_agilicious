"""
Photoreal replay of one recorded rollout in Blender (Eevee).

Builds a procedural 250-class quadrotor at true scale (arm length 0.125 m),
a sunlit flight area with 1 m grid lines, the goal ring and the CBF ground
barrier plane, then keyframes the drone pose (position + quaternion from the
flightlib rollout), prop spin and a smoothed chase camera, and renders a PNG
sequence. Run with Blender in background mode:

  blender -b --factory-startup -P scripts/render_blender.py -- \
      --data data --slug upside_down_0_vel --ctrl RL --out frames_bl \
      --res 630 590 --speed 0.5 --fps 50 --duration 5

Frame f (1-based) shows simulation time t = (f-1) * speed / fps.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--slug", required=True)
ap.add_argument("--ctrl", required=True, help="RL | RL+CBF | MPC")
ap.add_argument("--out", required=True)
ap.add_argument("--res", type=int, nargs=2, default=[630, 590])
ap.add_argument("--speed", type=float, default=0.5)
ap.add_argument("--fps", type=int, default=25)
ap.add_argument("--duration", type=float, default=5.0)
ap.add_argument("--slow_t", type=float, default=1.0, help="first slow_t sim-seconds play at --slow_speed")
ap.add_argument("--slow_speed", type=float, default=0.25)
ap.add_argument("--up_arrow", type=int, default=1, help="draw the body up-axis (thrust direction) arrow")
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--max_frames", type=int, default=0, help="render only the first N frames (testing)")
ap.add_argument("--cam_dist", type=float, default=1.25)
ap.add_argument("--cam_elev", type=float, default=10.0)
ap.add_argument("--cam_azim", type=float, default=-55.0)
ap.add_argument("--blend_out", default="", help="also save the .blend (debug)")
ap.add_argument("--cam_z", type=float, default=None,
                help="barrier view: fix the camera height (m) instead of following the drone vertically")
ap.add_argument("--target_z", type=float, default=None, help="barrier view: fixed look-at height (m)")
ap.add_argument("--barrier_fill", type=float, default=0.012, help="barrier plane opacity between grid lines")
ap.add_argument("--barrier_line", type=float, default=0.28, help="barrier grid-line opacity")
ap.add_argument("--barrier_size", type=float, default=10.0, help="barrier plane edge length (m)")
ap.add_argument("--only_frames", default="", help="comma-separated frame numbers to render (testing)")
a = ap.parse_args(argv)

CTRL_COLOR = {"RL": "#f47230", "RL+CBF": "#257de0", "MPC": "#00b894", "MPC+Con": "#f2a600"}


def hex_rgba(h, alpha=1.0):
    h = h.lstrip("#")
    srgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return (*lin, alpha)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
meta = json.load(open(os.path.join(a.data, a.slug + ".json"), encoding="utf-8"))
arr = np.load(os.path.join(a.data, a.slug + ".npz"))
cm = next(c for c in meta["controllers"] if c["name"] == a.ctrl)
key = cm["key"]
POS = arr[key + "_pos"].astype(float)
QUAT = arr[key + "_quat"].astype(float)
THR = arr[key + "_thrust"].astype(float)
if len(THR) == 0:
    THR = np.full((len(POS), 4), 1.9)
DT = float(meta["dt"])
GOAL = Vector(meta["goal"])
N = len(POS)

# Variable playback: the first slow_t sim-seconds at slow_speed (the flip), then speed.
# render_video.py uses the identical mapping, so panel frame i <-> sim time sim_time(i).
n_slow = int(round(a.slow_t / a.slow_speed * a.fps)) if a.slow_t > 0 else 0


def sim_time(i):  # i = 0-based frame index
    if i < n_slow:
        return i * a.slow_speed / a.fps
    return min(a.slow_t, a.duration) + (i - n_slow) * a.speed / a.fps


def frame_dt_at(i):
    return (a.slow_speed if i < n_slow else a.speed) / a.fps


n_frames = n_slow + int(round(max(a.duration - a.slow_t, 0.0) / a.speed * a.fps)) + 1
if cm["crashed"]:  # nothing moves once the wreck has settled; the compositor holds the last frame
    n_frames = min(n_frames, next(i for i in range(n_frames + 1) if sim_time(i) >= cm["t_crash"] + 0.6) + 1)
if a.max_frames:
    n_frames = min(n_frames, a.max_frames)


def sample(t):
    k = t / DT
    i0 = int(math.floor(k))
    if i0 >= N - 1:
        return Vector(POS[-1]), Quaternion(QUAT[-1]).normalized(), THR[min(N - 1, len(THR) - 1)]
    al = k - i0
    p = Vector(POS[i0]).lerp(Vector(POS[i0 + 1]), al)
    q0 = Quaternion(QUAT[i0]).normalized()
    q1 = Quaternion(QUAT[i0 + 1]).normalized()
    q = q0.slerp(q1, al)
    return p, q, THR[min(i0, len(THR) - 1)]


# ---------------------------------------------------------------------------
# Scene / materials helpers
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        scene.render.engine = eng
        break
    except TypeError:
        pass
scene.unit_settings.system = "METRIC"
ee = scene.eevee
ee.taa_render_samples = a.samples
for attr, val in (("use_shadows", True), ("use_raytracing", False), ("shadow_ray_count", 1),
                  ("shadow_step_count", 4), ("use_gtao", False)):
    if hasattr(ee, attr):
        try:
            setattr(ee, attr, val)
        except Exception:
            pass
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.45
if hasattr(ee, "motion_blur_steps"):
    ee.motion_blur_steps = 1
scene.view_settings.view_transform = "AgX"
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
scene.render.resolution_x, scene.render.resolution_y = a.res
scene.render.resolution_percentage = 100
scene.render.fps = a.fps
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.film_transparent = False
scene.frame_start, scene.frame_end = 1, n_frames


def mat(name, color, rough=0.5, metal=0.0, emit=None, emit_strength=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color if len(color) == 4 else (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if coat and "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.08
    if emit is not None:
        b.inputs["Emission Color"].default_value = emit
        b.inputs["Emission Strength"].default_value = emit_strength
    if alpha < 1.0:
        b.inputs["Alpha"].default_value = alpha
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "BLENDED"
        else:
            m.blend_method = "BLEND"
    return m


def link(obj, parent=None, material=None):
    bpy.context.collection.objects.link(obj) if obj.name not in bpy.context.collection.objects else None
    if parent is not None:
        obj.parent = parent
    if material is not None:
        obj.data.materials.clear()
        obj.data.materials.append(material)
    return obj


def add(prim, parent=None, material=None, bevel=0.0, smooth=False, **kw):
    getattr(bpy.ops.mesh, prim)(**kw)
    o = bpy.context.active_object
    if bevel > 0:
        md = o.modifiers.new("bev", "BEVEL")
        md.width, md.segments = bevel, 2
    if smooth:
        bpy.ops.object.shade_smooth()
    if parent is not None:
        o.parent = parent
    if material is not None:
        o.data.materials.append(material)
    return o


def empty(name, loc=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    e.location = loc
    if parent is not None:
        e.parent = parent
    return e


# ---------------------------------------------------------------------------
# World: sky + sun
# ---------------------------------------------------------------------------
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wl = world.node_tree.links
bg = wn["Background"]
sky = wn.new("ShaderNodeTexSky")
try:
    sky.sky_type = "NISHITA"
    sky.sun_elevation = math.radians(38)
    sky.sun_rotation = math.radians(210)
    sky.altitude = 200
    sky.air_density = 1.2
    sky.dust_density = 1.5
    bg.inputs["Strength"].default_value = 0.22
except Exception:
    sky.sky_type = "HOSEK_WILKIE"
    bg.inputs["Strength"].default_value = 1.0
wl.new(sky.outputs["Color"], bg.inputs["Color"])

sun_data = bpy.data.lights.new("Sun", "SUN")
sun_data.energy = 3.2
sun_data.angle = math.radians(2.0)
sun_data.color = (1.0, 0.96, 0.9)
sun = bpy.data.objects.new("Sun", sun_data)
scene.collection.objects.link(sun)
# direction consistent with the sky's sun (elevation 38 deg, azimuth 210 deg)
sun.rotation_euler = Euler((math.radians(90 - 38), 0, math.radians(210 + 90)), "XYZ")

# ---------------------------------------------------------------------------
# Ground: tarmac with 1 m grid lines, landing pad, scenery
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 0, 0))
ground = bpy.context.active_object
gm = bpy.data.materials.new("Tarmac")
gm.use_nodes = True
nt = gm.node_tree
N_ = nt.nodes
L_ = nt.links
bsdf = N_["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 0.92
if "Specular IOR Level" in bsdf.inputs:
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
tc = N_.new("ShaderNodeTexCoord")
noise = N_.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 6.0
noise.inputs["Detail"].default_value = 12.0
L_.new(tc.outputs["Object"], noise.inputs["Vector"])
ramp = N_.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.055, 0.055, 0.052, 1)
ramp.color_ramp.elements[1].color = (0.12, 0.115, 0.108, 1)
L_.new(noise.outputs["Fac"], ramp.inputs["Fac"])
big = N_.new("ShaderNodeTexNoise")
big.inputs["Scale"].default_value = 0.15
L_.new(tc.outputs["Object"], big.inputs["Vector"])
mixbig = N_.new("ShaderNodeMix")
mixbig.data_type = "RGBA"
mixbig.inputs["Factor"].default_value = 0.35
L_.new(ramp.outputs["Color"], mixbig.inputs["A"])
bigr = N_.new("ShaderNodeValToRGB")
bigr.color_ramp.elements[0].color = (0.05, 0.05, 0.048, 1)
bigr.color_ramp.elements[1].color = (0.1, 0.098, 0.092, 1)
L_.new(big.outputs["Fac"], bigr.inputs["Fac"])
L_.new(bigr.outputs["Color"], mixbig.inputs["B"])
# grid lines every 1 m (within a 24 m square around the origin)
sep = N_.new("ShaderNodeSeparateXYZ")
L_.new(tc.outputs["Object"], sep.inputs["Vector"])


def line_mask(axis_out):
    fr = N_.new("ShaderNodeMath"); fr.operation = "PINGPONG"; fr.inputs[1].default_value = 0.5
    L_.new(axis_out, fr.inputs[0])
    lt = N_.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.012
    L_.new(fr.outputs[0], lt.inputs[0])
    return lt


mx, my = line_mask(sep.outputs["X"]), line_mask(sep.outputs["Y"])
both = N_.new("ShaderNodeMath"); both.operation = "MAXIMUM"
L_.new(mx.outputs[0], both.inputs[0]); L_.new(my.outputs[0], both.inputs[1])
# fade grid out beyond ~12 m from the origin
dist = N_.new("ShaderNodeVectorMath"); dist.operation = "LENGTH"
L_.new(tc.outputs["Object"], dist.inputs[0])
fade = N_.new("ShaderNodeMapRange")
fade.inputs["From Min"].default_value = 9.0
fade.inputs["From Max"].default_value = 14.0
fade.inputs["To Min"].default_value = 0.55
fade.inputs["To Max"].default_value = 0.0
L_.new(dist.outputs["Value"], fade.inputs["Value"])
gmul = N_.new("ShaderNodeMath"); gmul.operation = "MULTIPLY"
L_.new(both.outputs[0], gmul.inputs[0]); L_.new(fade.outputs["Result"], gmul.inputs[1])
mixl = N_.new("ShaderNodeMix"); mixl.data_type = "RGBA"
mixl.inputs["B"].default_value = (0.34, 0.34, 0.32, 1)
L_.new(gmul.outputs[0], mixl.inputs["Factor"])
L_.new(mixbig.outputs["Result"], mixl.inputs["A"])
L_.new(mixl.outputs["Result"], bsdf.inputs["Base Color"])
bump = N_.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.25
noise2 = N_.new("ShaderNodeTexNoise"); noise2.inputs["Scale"].default_value = 140.0
L_.new(tc.outputs["Object"], noise2.inputs["Vector"])
L_.new(noise2.outputs["Fac"], bump.inputs["Height"])
L_.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
ground.data.materials.append(gm)

# grass beyond the tarmac
bpy.ops.mesh.primitive_circle_add(vertices=96, radius=300, fill_type="NGON", location=(0, 0, -0.01))
grass = bpy.context.active_object
grass.data.materials.append(mat("Grass", (0.05, 0.09, 0.03), rough=0.95))
bpy.ops.mesh.primitive_circle_add(vertices=96, radius=22, fill_type="NGON", location=(0, 0, 0.0005))
tarmac_disc = bpy.context.active_object
tarmac_disc.data.materials.append(gm)
ground.hide_render = True  # the disc + grass replace the big plane

# landing pad under the goal
pad = add("primitive_cylinder_add", radius=0.75, depth=0.012, location=(GOAL.x, GOAL.y, 0.006),
          material=mat("Pad", (0.03, 0.03, 0.035), rough=0.6), vertices=64)
add("primitive_torus_add", major_radius=0.62, minor_radius=0.018, location=(GOAL.x, GOAL.y, 0.012),
    material=mat("PadRing", (0.85, 0.85, 0.82), rough=0.5), major_segments=64, minor_segments=8)
bpy.ops.object.text_add(location=(GOAL.x - 0.16, GOAL.y - 0.2, 0.0125))
txt = bpy.context.active_object
txt.data.body = "H"
txt.data.size = 0.55
txt.data.extrude = 0.0005
txt.data.materials.append(mat("PadH", (0.85, 0.85, 0.82), rough=0.5))

# goal ring (glowing, horizontal)
add("primitive_torus_add", major_radius=0.32, minor_radius=0.01, location=tuple(GOAL),
    material=mat("Goal", (1, 1, 1), emit=(1.0, 0.97, 0.9, 1), emit_strength=5.0),
    major_segments=64, minor_segments=10)

# CBF ground barrier (z = 1 m): faint holographic plane with grid
barrier_z = [-(b["q"]) for b in meta["barriers"] if b["n"][2] > 0.5] + [b["q"] for b in meta["barriers"] if b["n"][2] < -0.5]
for z in barrier_z:
    bpy.ops.mesh.primitive_plane_add(size=a.barrier_size, location=(GOAL.x, GOAL.y, z))
    bp = bpy.context.active_object
    bm = bpy.data.materials.new("Barrier")
    bm.use_nodes = True
    bn = bm.node_tree.nodes
    bl = bm.node_tree.links
    bn.remove(bn["Principled BSDF"])
    out = bn["Material Output"]
    em = bn.new("ShaderNodeEmission"); em.inputs["Color"].default_value = hex_rgba("#ff3b3b")
    em.inputs["Strength"].default_value = 1.2
    tr = bn.new("ShaderNodeBsdfTransparent")
    tco = bn.new("ShaderNodeTexCoord")
    sx = bn.new("ShaderNodeSeparateXYZ"); bl.new(tco.outputs["Object"], sx.inputs["Vector"])
    masks = []
    for o in (sx.outputs["X"], sx.outputs["Y"]):
        pp = bn.new("ShaderNodeMath"); pp.operation = "PINGPONG"; pp.inputs[1].default_value = 0.5
        bl.new(o, pp.inputs[0])
        lt = bn.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.006
        bl.new(pp.outputs[0], lt.inputs[0])
        masks.append(lt)
    mxm = bn.new("ShaderNodeMath"); mxm.operation = "MAXIMUM"
    bl.new(masks[0].outputs[0], mxm.inputs[0]); bl.new(masks[1].outputs[0], mxm.inputs[1])
    fac = bn.new("ShaderNodeMapRange")
    fac.inputs["To Min"].default_value = a.barrier_fill
    fac.inputs["To Max"].default_value = a.barrier_line
    bl.new(mxm.outputs[0], fac.inputs["Value"])
    # radial fade at the plane's edge
    ln = bn.new("ShaderNodeVectorMath"); ln.operation = "LENGTH"; bl.new(tco.outputs["Generated"], ln.inputs[0])
    mix = bn.new("ShaderNodeMixShader")
    bl.new(fac.outputs["Result"], mix.inputs["Fac"])
    bl.new(tr.outputs[0], mix.inputs[1]); bl.new(em.outputs[0], mix.inputs[2])
    bl.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(bm, "surface_render_method"):
        bm.surface_render_method = "BLENDED"
    else:
        bm.blend_method = "BLEND"
    bp.data.materials.append(bm)
    bp.visible_shadow = False

# distant trees and a hangar for parallax / horizon detail
rng = random.Random(7)
trunk_m = mat("Trunk", (0.07, 0.045, 0.03), rough=0.9)
leaf_ms = [mat("Leaf%d" % i, c, rough=0.85) for i, c in enumerate([(0.035, 0.08, 0.025), (0.05, 0.1, 0.03),
                                                                    (0.03, 0.065, 0.03)])]
bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=2.5, vertices=8)
trunk_proto = bpy.context.active_object; trunk_proto.data.materials.append(trunk_m); trunk_proto.hide_render = True
bpy.ops.mesh.primitive_ico_sphere_add(radius=1.0, subdivisions=4)
bpy.ops.object.shade_smooth()
crown_proto = bpy.context.active_object; crown_proto.hide_render = True
for i in range(90):
    r = rng.uniform(32, 90)
    th = rng.uniform(0, 2 * math.pi)
    x, y = GOAL.x + r * math.cos(th), GOAL.y + r * math.sin(th)
    s = rng.uniform(0.8, 1.6)
    t = bpy.data.objects.new("trunk%d" % i, trunk_proto.data); scene.collection.objects.link(t)
    t.location = (x, y, 1.25 * s); t.scale = (s, s, s)
    c = bpy.data.objects.new("crown%d" % i, crown_proto.data.copy()); scene.collection.objects.link(c)
    c.data.materials.append(rng.choice(leaf_ms))
    c.location = (x, y, (2.5 + 1.4) * s); c.scale = (1.9 * s, 1.9 * s, 2.3 * s)
# ---------------------------------------------------------------------------
# Quadrotor (true scale, X configuration, body +x = front)
# ---------------------------------------------------------------------------
color = hex_rgba(CTRL_COLOR.get(a.ctrl, "#888888"))
carbon = bpy.data.materials.new("Carbon")
carbon.use_nodes = True
cn = carbon.node_tree.nodes
cb = cn["Principled BSDF"]
cb.inputs["Base Color"].default_value = (0.012, 0.012, 0.014, 1)
cb.inputs["Roughness"].default_value = 0.32
if "Coat Weight" in cb.inputs:
    cb.inputs["Coat Weight"].default_value = 0.6
    cb.inputs["Coat Roughness"].default_value = 0.1
chk = cn.new("ShaderNodeTexChecker"); chk.inputs["Scale"].default_value = 900
chk.inputs["Color1"].default_value = (0.008, 0.008, 0.01, 1)
chk.inputs["Color2"].default_value = (0.03, 0.03, 0.034, 1)
carbon.node_tree.links.new(chk.outputs["Color"], cb.inputs["Base Color"])
alu = mat("Alu", (0.55, 0.56, 0.58), rough=0.28, metal=1.0)
anod = mat("Anodized", color, rough=0.3, metal=0.85)
blackp = mat("BlackPlastic", (0.015, 0.015, 0.015), rough=0.45)
propm = mat("Prop", color, rough=0.35, coat=0.3)
propdisc = mat("PropDisc", color, rough=0.5, alpha=0.10)
batt = mat("Battery", (0.02, 0.02, 0.022), rough=0.55)
label = mat("Label", (0.10, 0.10, 0.11), rough=0.4)
strap = mat("Strap", (0.35, 0.02, 0.02), rough=0.7)
lens = mat("Lens", (0.01, 0.01, 0.02), rough=0.05, metal=0.2)
led_w = mat("LEDw", (1, 1, 1), emit=(1, 1, 1, 1), emit_strength=25)
led_r = mat("LEDr", (1, 0, 0), emit=(1, 0.05, 0.02, 1), emit_strength=25)

drone = empty("Drone")
body = empty("Body", parent=drone)
ARM = 0.125
s45 = ARM / math.sqrt(2)
motors = [(s45, -s45), (s45, s45), (-s45, s45), (-s45, -s45)]   # FR, FL, RL, RR
spin_dir = [1, -1, 1, -1]

# frame plates and stack
add("primitive_cube_add", size=1, location=(0, 0, -0.004), scale=(0.115, 0.07, 0.003), parent=body,
    material=carbon, bevel=0.003)
add("primitive_cube_add", size=1, location=(0, 0, 0.022), scale=(0.095, 0.055, 0.0025), parent=body,
    material=carbon, bevel=0.003)
for sx in (-0.04, 0.04):
    for sy in (-0.022, 0.022):
        add("primitive_cylinder_add", radius=0.0025, depth=0.026, location=(sx, sy, 0.009), parent=body,
            material=alu, vertices=10)
# flight controller stack (green PCB look) between plates
add("primitive_cube_add", size=1, location=(0, 0, 0.006), scale=(0.036, 0.036, 0.004), parent=body,
    material=mat("PCB", (0.01, 0.06, 0.03), rough=0.5), bevel=0.001)
# arms
for (mx_, my_) in motors:
    ang = math.atan2(my_, mx_)
    add("primitive_cube_add", size=1, location=(mx_ / 2, my_ / 2, -0.004), scale=(ARM + 0.012, 0.016, 0.0045),
        rotation=(0, 0, ang), parent=body, material=carbon, bevel=0.002)
# motors + props
props = []
for i, (mx_, my_) in enumerate(motors):
    add("primitive_cylinder_add", radius=0.0145, depth=0.006, location=(mx_, my_, 0.0), parent=body,
        material=blackp, vertices=24)
    add("primitive_cylinder_add", radius=0.0138, depth=0.013, location=(mx_, my_, 0.0095), parent=body,
        material=anod, vertices=32, bevel=0.0015, smooth=True)
    add("primitive_cylinder_add", radius=0.0025, depth=0.012, location=(mx_, my_, 0.019), parent=body,
        material=alu, vertices=12)
    pe = empty("Prop%d" % i, loc=(mx_, my_, 0.0205), parent=body)
    add("primitive_cylinder_add", radius=0.0065, depth=0.006, location=(0, 0, 0), parent=pe, material=propm,
        vertices=16)
    for bsign in (1, -1):
        bl_ = add("primitive_cube_add", size=1, location=(bsign * 0.036, 0, 0.0), scale=(0.058, 0.0125, 0.0018),
                  rotation=(bsign * math.radians(14) * spin_dir[i], 0, 0), parent=pe, material=propm, bevel=0.0008)
        # taper: shrink the tip
        tw = bl_.modifiers.new("taper", "SIMPLE_DEFORM")
        tw.deform_method = "TAPER"; tw.factor = -0.6; tw.deform_axis = "X"
    add("primitive_cylinder_add", radius=0.064, depth=0.0005, location=(0, 0, 0.0005), parent=pe,
        material=propdisc, vertices=48)
    props.append(pe)
    # arm-tip LEDs underneath: white front, red rear
    add("primitive_uv_sphere_add", radius=0.0035, location=(mx_ * 0.82, my_ * 0.82, -0.0085), parent=body,
        material=(led_w if mx_ > 0 else led_r), segments=10, ring_count=6)
# battery with strap and label
add("primitive_cube_add", size=1, location=(-0.004, 0, 0.0385), scale=(0.075, 0.036, 0.03), parent=body,
    material=batt, bevel=0.004)
add("primitive_cube_add", size=1, location=(-0.004, 0, 0.0385), scale=(0.04, 0.0365, 0.0305), parent=body,
    material=label, bevel=0.003)
add("primitive_cube_add", size=1, location=(0.02, 0, 0.0385), scale=(0.008, 0.038, 0.0315), parent=body,
    material=strap, bevel=0.001)
# FPV camera at the front
add("primitive_cube_add", size=1, location=(0.05, 0, 0.012), scale=(0.019, 0.019, 0.019), parent=body,
    material=blackp, bevel=0.002)
add("primitive_cylinder_add", radius=0.0065, depth=0.01, location=(0.061, 0, 0.013), rotation=(0, math.radians(90), 0),
    parent=body, material=lens, vertices=20)
# GPS mast at the back
add("primitive_cylinder_add", radius=0.0018, depth=0.035, location=(-0.05, 0, 0.04), parent=body, material=blackp,
    vertices=8)
add("primitive_cylinder_add", radius=0.014, depth=0.005, location=(-0.05, 0, 0.058), parent=body, material=blackp,
    vertices=24, bevel=0.001)

if a.up_arrow:
    arrow_m = mat("Arrow", color, emit=color, emit_strength=2.5)
    add("primitive_cylinder_add", radius=0.0045, depth=0.20, location=(0, 0, 0.065 + 0.10), parent=body,
        material=arrow_m, vertices=12)
    add("primitive_cone_add", radius1=0.016, radius2=0.0, depth=0.045, location=(0, 0, 0.065 + 0.20 + 0.0225),
        parent=body, material=arrow_m, vertices=20)

# ---------------------------------------------------------------------------
# Camera rig
# ---------------------------------------------------------------------------
cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 35
cam_data.clip_start = 0.02
cam_data.clip_end = 800
cam_data.dof.use_dof = True
cam_data.dof.aperture_fstop = 2.0
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
target = empty("CamTarget")
cam_data.dof.focus_object = drone
tc_ = cam.constraints.new("TRACK_TO")
tc_.target = target
tc_.track_axis = "TRACK_NEGATIVE_Z"
tc_.up_axis = "UP_Y"

# ---------------------------------------------------------------------------
# Keyframes
# ---------------------------------------------------------------------------
el, az = math.radians(a.cam_elev), math.radians(a.cam_azim)
offset = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))) * a.cam_dist
drone.rotation_mode = "QUATERNION"
smooth = None
prev_q = None
prop_ang = [0.0] * 4
hover_per_motor = 0.774 * 9.81 / 4
t0 = time.time()
for f in range(1, n_frames + 1):
    t = sim_time(f - 1)
    p, q, thr = sample(t)
    if prev_q is not None and prev_q.dot(q) < 0:
        q = Quaternion((-q.w, -q.x, -q.y, -q.z))
    prev_q = q
    drone.location = p
    drone.rotation_quaternion = q
    drone.keyframe_insert("location", frame=f)
    drone.keyframe_insert("rotation_quaternion", frame=f)
    ended = t >= (N - 1) * DT
    for i, pe in enumerate(props):
        rate = 0.0 if (ended and cm["crashed"]) else 38.0 * math.sqrt(max(thr[i], 0.0) / hover_per_motor)
        prop_ang[i] += spin_dir[i] * math.radians(rate) * frame_dt_at(f - 1) / 0.02
        pe.rotation_euler = (0, 0, prop_ang[i])
        pe.keyframe_insert("rotation_euler", index=2, frame=f)
    # smoothed chase target (critically damped-ish exponential filter)
    smooth = p.copy() if smooth is None else smooth.lerp(p, 0.3)
    tgt = smooth.copy()
    tgt.z = max(tgt.z, 0.25)
    if a.target_z is not None:  # barrier view: keep the barrier at a fixed place in the frame
        tgt.z = a.target_z
    target.location = tgt
    target.keyframe_insert("location", frame=f)
    cpos = tgt + offset
    if a.cam_z is not None:
        cpos.z = a.cam_z
    cpos.z = max(cpos.z, 0.35)
    cam.location = cpos
    cam.keyframe_insert("location", frame=f)

for ob in bpy.data.objects:
    ad = ob.animation_data
    if ad and ad.action:
        fcs = getattr(ad.action, "fcurves", None)
        if fcs is None:  # layered actions (4.4+)
            fcs = [fc for layer in ad.action.layers for strip in layer.strips
                   for cb_ in strip.channelbags for fc in cb_.fcurves]
        for fc in fcs:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
print(f"[render_blender] keyframed {n_frames} frames in {time.time() - t0:.1f}s")

# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
out_dir = os.path.join(a.out, a.slug, key)
os.makedirs(out_dir, exist_ok=True)
scene.render.filepath = os.path.join(out_dir, "")
if a.blend_out:
    bpy.ops.wm.save_as_mainfile(filepath=a.blend_out)
t0 = time.time()
if a.only_frames:
    fl = [int(x) for x in a.only_frames.split(",")]
    for fr in fl:
        scene.frame_set(fr)
        scene.render.filepath = os.path.join(out_dir, f"{fr:04d}.png")
        bpy.ops.render.render(write_still=True)
    n_frames = len(fl)
else:
    bpy.ops.render.render(animation=True)
el_t = time.time() - t0
print(f"[render_blender] rendered {n_frames} frames in {el_t:.1f}s ({el_t / n_frames:.2f}s/frame) -> {out_dir}")
