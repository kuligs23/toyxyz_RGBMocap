# GEM-X Mocap Import (Blender add-on)
#
# Imports a GEM-X motion capture take produced by RGB MoCap and retargets it
# onto your character rig in the current .blend.
#
# Source: the take written by the app's retarget stage, e.g.
#   .../characters/<id>/animation-<hash>/take-N/
# Pick its animation.blend in the file browser (or paste a take folder /
# .blend path). The rig descriptor (<kind>-rig.json: bone name map + armature
# name) and receipt.json (source fps) are read from the same directory when
# present; otherwise a built-in bone name table and 30 fps apply.
#
# What it does (v1.5):
#   - Loads only the mocap action + take armature rest data from the take
#     (nothing else from the take file is kept).
#   - Solves your rig's CONTROL bones for every take sample: spine/neck/head
#     via a least-squares fit on the hips/chest controls, legs with an exact
#     closed-form 2-bone IK pre-solve (knee pinned to the take side) that the
#     rig's own IK solver then confirms, arms on their FK controls, fingers
#     on their master bones (position + curl via the masters' scale.y).
#   - Writes those control-bone channels onto an action named "GEM-X Retarget"
#     (created, or replaced if it already exists): one key per take sample,
#     LINEAR. Every bone shows up in the Dope Sheet with editable keys, and
#     your rig's constraint network (FK/IK, stretch, foot roll, finger
#     drivers) propagates the pose to the deform bones and mesh - exactly like
#     a hand-keyed clip.
#   - The take plays with legs in IK mode and arms in FK mode (the rig's
#     slider defaults). BOTH leg control sets are keyed, so flipping legs to
#     FK keeps the mocap pose instead of collapsing to rest. Flipping arms to
#     IK is your choice; the elbow side then depends on the solver's start.
#   - Adds the action as a new NLA track that is MUTED by default: your
#     existing clips play exactly as before, bit for bit. To watch the mocap,
#     SOLO the "GEM-X Retarget" track in the Dope Sheet / Timeline (the
#     headphones button next to the mute button). Solo - not un-mute - is
#     required so your active clip's root motion does not mix into the take.
#   - Adds a second, always-on NLA track "GEM-X Restore" that pins every
#     channel your clips do NOT animate at its pristine value for the
#     timeline. Blender flushes evaluated values back into stored pose while
#     you scrub the mocap soloed; without this track that would corrupt your
#     old clips afterwards. With it, switching back to any of your clips is
#     bit-identical no matter how long you scrubbed (verified during import).
#     Leave the track unmuted; delete it only if you also delete the mocap.
#   - Channels that BOTH your clips and the mocap key (finger-curl sliders,
#     IK_FK switches) are not pinned by the restore track (pinning would
#     override your clips). Their pre-import values are stored on the
#     armature instead, and "Reset Stored Pose" restores them after you have
#     scrubbed the mocap.
#
# Your rig, meshes and existing animations are not modified: the plain action
# slot is left untouched, all keys live inside the mocap action only, and a
# self-check (mocap playback + rig actually follows + old-clip baseline +
# post-scrub recovery) runs before anything is kept. On any mismatch the
# import aborts and leaves the file as it was.

bl_info = {
    "name": "GEM-X Mocap Import",
    "author": "RGB MoCap",
    "version": (1, 5, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > GEM-X; File > Import",
    "description": "Import a GEM-X mocap take from RGB MoCap and record it onto your character rig's control bones as a switchable, editable mocap action",
    "category": "Import-Export",
}

import bisect
import json
import math
import os
import re
import time

import bpy
from bpy.props import (
    BoolProperty,
    FloatProperty,
    PointerProperty,
    StringProperty,
)
from mathutils import Matrix, Vector, Quaternion

DEFAULT_ACTION_NAME = 'GEM-X Retarget'
RESTORE_ACTION_NAME = 'GEM-X Restore'
PRISTINE_PROP = 'gemx_pristine_v2'

_BONE_RE = re.compile(r'^pose\.bones\["(.+?)"\]\.(\w+)$')


# --- Blender 4.x / 5.x action API compatibility -----------------------------
# Both versions support the layered action layout (slots -> layers -> strips ->
# channelbags). It is the ONLY layout an NLA strip will actually apply: fcurves
# parked in the legacy flat pool end up in a "Legacy Slot" that no strip
# points at, so nothing plays. The helpers below always build/read that layout.

def _action_fcurves(action):
    """All fcurves of an action, deduplicated (a 4.x action exposes the same
    fcurves through both the flat pool and the layered view)."""
    out = {}
    if hasattr(action, 'fcurves'):
        for fc in action.fcurves:
            out[(fc.data_path, fc.array_index)] = fc
    for layer in getattr(action, 'layers', ()):
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    out[(fc.data_path, fc.array_index)] = fc
    return list(out.values())


def _new_action_with_slot(name, slot_name):
    """Create an action with one OBJECT slot and one empty KEYFRAME strip,
    returning (action, slot, channelbag) ready to receive fcurves."""
    act = bpy.data.actions.new(name)
    slot = act.slots.new(id_type='OBJECT', name=slot_name)
    layer = act.layers.new(name)
    kstrip = layer.strips.new(type='KEYFRAME')
    bag = kstrip.channelbags.new(slot)
    return act, slot, bag


def _fallback_aliases():
    """Original glTF-style bone name -> Mixamo name.

    Mirrors RGB MoCap's mocap/retarget/mapping.py HUMANOID_ALIASES table; used only
    when the take folder has no gltf-rig.json to provide the exact map.
    """
    d = {
        'pelvis': 'Hips',
        'spine_01': 'Spine', 'spine_02': 'Spine1', 'spine_03': 'Spine2',
        'neck_01': 'Neck',
        'clavicle_l': 'LeftShoulder', 'clavicle_r': 'RightShoulder',
        'thigh_l': 'LeftUpLeg', 'thigh_r': 'RightUpLeg',
        'calf_l': 'LeftLeg', 'calf_r': 'RightLeg',
        'foot_l': 'LeftFoot', 'foot_r': 'RightFoot',
        'ball_l': 'LeftToeBase', 'ball_r': 'RightToeBase',
        'upperarm_l': 'LeftArm', 'upperarm_r': 'RightArm',
        'lowerarm_l': 'LeftForeArm', 'lowerarm_r': 'RightForeArm',
        'hand_l': 'LeftHand', 'hand_r': 'RightHand',
    }
    for _src, _dst in (('l', 'Left'), ('r', 'Right')):
        for _finger, _mix in (('thumb', 'Thumb'), ('index', 'Index'),
                              ('middle', 'Middle'), ('ring', 'Ring'),
                              ('pinky', 'Pinky')):
            for _i in (1, 2, 3):
                d['%s_0%d_%s' % (_finger, _i, _src)] = '%sHand%s%d' % (_dst, _mix, _i)
    return d


def _find_target_armature():
    active = bpy.context.view_layer.objects.active
    if active is not None and active.type == 'ARMATURE':
        return active
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    if len(arms) == 1:
        return arms[0]
    if not arms:
        raise RuntimeError('No armature found in this file.')
    names = ', '.join(sorted(o.name for o in arms))
    raise RuntimeError('Multiple armatures present (%s). Select the one to retarget and retry.' % names)


def _resolve_take(filepath):
    """Return (blend_path, take_dir or None) from a .blend path or a folder.

    Picking animation.blend directly also works; its parent directory is then
    searched for gltf-rig.json / receipt.json (the take layout has them there).
    """
    p = os.path.abspath(filepath)
    if os.path.isdir(p):
        blend = os.path.join(p, 'animation.blend')
        if not os.path.isfile(blend):
            raise RuntimeError('No animation.blend found in %s' % p)
        return blend, p
    if os.path.isfile(p):
        return p, os.path.dirname(p)
    raise RuntimeError('Not a folder or an existing file: %s' % filepath)


def _load_mocap_action(blend_path, armature_name=None):
    """Load the take's action (and its armature object, for rest data) into
    this session. Returns (action, new_actions, new_objects, take_arm_data);
    callers must remove anything they do not keep."""
    before_actions = set(bpy.data.actions)
    before_objects = set(bpy.data.objects)
    with bpy.data.libraries.load(str(blend_path)) as (data_from, data_to):
        names = list(data_from.actions)
        if not names:
            raise RuntimeError('No animation found in %s' % blend_path)
        pick = 'ArmatureAction' if 'ArmatureAction' in names else names[0]
        if len(names) > 1:
            print('GEM-X retarget: using action "%s" (others in file: %s)' % (
                pick, ', '.join(n for n in names if n != pick)))
        data_to.actions = [pick]
        if armature_name and armature_name in data_from.objects:
            data_to.objects = [armature_name]
    new_actions = [a for a in bpy.data.actions if a not in before_actions]
    new_objects = [o for o in bpy.data.objects if o not in before_objects]
    if not new_actions:
        raise RuntimeError('Could not load the mocap action from %s' % blend_path)
    take_arm_data = None
    for o in new_objects:
        if o.type == 'ARMATURE':
            take_arm_data = o.data
    return new_actions[0], new_actions, new_objects, take_arm_data


def _find_rig_json(take_dir):
    """Locate the take's rig descriptor. The app names it <kind>-rig.json
    (gltf-rig.json for glTF characters, blend-rig.json for .blend ones)."""
    if not take_dir:
        return None
    preferred = os.path.join(take_dir, 'gltf-rig.json')
    if os.path.isfile(preferred):
        return preferred
    try:
        candidates = sorted(f for f in os.listdir(take_dir) if f.endswith('-rig.json'))
    except OSError:
        return None
    return os.path.join(take_dir, candidates[0]) if candidates else None


def _build_bone_map(take_dir, user_map_text):
    """Return (mocap_name -> rig_name map, source label)."""
    auto = {}
    label = 'built-in fallback table'
    rig_json = _find_rig_json(take_dir)
    if rig_json:
        try:
            rename = json.load(open(rig_json, encoding='utf8')).get('rename', {})
            auto = {v: k for k, v in rename.items()}  # Mixamo -> original
            label = '%s (%d entries)' % (os.path.basename(rig_json), len(auto))
        except Exception as e:
            print('GEM-X retarget: could not read %s (%s); using built-in map' % (rig_json, e))
    if not auto:
        auto = {v: k for k, v in _fallback_aliases().items()}
    for part in user_map_text.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' not in part:
            raise RuntimeError('Name map entries must be "mocap name:rig name", got %r' % part)
        src, dst = part.split(':', 1)
        auto[src.strip()] = dst.strip()
    return auto, label


def _snap_armature(arm):
    """Snapshot stored pose + constraint influences. Depsgraph evaluations
    flush animated channel values back into the original data; saving after an
    un-restored eval would bake mocap values into the file and leak them into
    every clip that reads a channel outside the strip range. Captures both
    rotation representations because bones with non-default euler orders
    (ZXY/YXZ/...) are flushed through rotation_euler, not the quaternion."""
    snap = {}
    for b in arm.data.bones:
        pb = arm.pose.bones[b.name]
        snap[(b.name, 'loc')] = tuple(pb.location)
        snap[(b.name, 'rot')] = tuple(pb.rotation_quaternion)
        snap[(b.name, 'rote')] = tuple(pb.rotation_euler)
        snap[(b.name, 'scale')] = tuple(pb.scale)
        snap[(b.name, 'mode')] = pb.rotation_mode
    cons = {}
    for b in arm.data.bones:
        for ci, c in enumerate(arm.pose.bones[b.name].constraints):
            cons[(b.name, ci)] = c.influence
    return snap, cons


def _restore_armature(arm, snap, cons):
    for (bn, which), v in snap.items():
        pb = arm.pose.bones[bn]
        if which == 'loc':
            pb.location = v
        elif which == 'rot':
            pb.rotation_quaternion = v
        elif which == 'rote':
            pb.rotation_euler = v
        elif which == 'scale':
            pb.scale = v
    for (bn, ci), v in cons.items():
        arm.pose.bones[bn].constraints[ci].influence = v


def _user_keyed_channels(skip_actions):
    """Set of (data_path, array_index) keyed by any action NOT in skip_actions."""
    out = set()
    for a in bpy.data.actions:
        if a in skip_actions:
            continue
        for fc in _action_fcurves(a):
            out.add((fc.data_path, fc.array_index))
    return out


def _build_restore_track(target, ad, snap, cons_snap, last_t, skip_actions):
    """Create the always-on 'GEM-X Restore' track: constant fcurves that pin
    every channel no user action animates at its pristine value.

    Rationale: while the mocap plays soloed, Blender flushes evaluated values
    back into stored pose (deform/helper bone transforms) and constraint
    influences. After switching back, any channel your clips do not key
    themselves would then read that contaminated stored state. Pinning those
    channels at their pristine values on a top track makes delivered-state
    playback bit-identical regardless of what was flushed; the track is muted
    while the mocap is soloed (solo mutes everything else), so it never
    interferes with the mocap itself.

    skip_actions must contain every non-user action currently in bpy.data -
    notably the take's source action, which is still loaded at this point and
    whose channels use the TAKE bone names; counting those as user-keyed would
    leave exactly the retargeted bones unpinned. The mocap action itself is
    also skipped: channels it keys alone (e.g. MCH-shin_ik pre-solves) get
    pinned at rest, which is what you want after a scrub.

    Returns the new NlaTrack."""
    user_keyed = _user_keyed_channels(skip_actions)

    act = bpy.data.actions.new(RESTORE_ACTION_NAME)
    slot = act.slots.new(id_type='OBJECT', name=target.name)
    layer = act.layers.new(RESTORE_ACTION_NAME)
    kstrip = layer.strips.new(type='KEYFRAME')
    bag = kstrip.channelbags.new(slot)

    def const_fc(dp, idx, v):
        fc = bag.fcurves.new(data_path=dp, index=idx)
        fc.keyframe_points.add(2)
        fc.keyframe_points[0].co = (1.0, v)
        fc.keyframe_points[1].co = (last_t + 9999.0, v)
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'

    n_tr = n_inf = 0
    for b in target.data.bones:
        bn = b.name
        st_loc = snap[(bn, 'loc')]
        st_rot = snap[(bn, 'rot')]
        st_rote = snap[(bn, 'rote')]
        mode = snap[(bn, 'mode')]
        if ('pose.bones["%s"].location' % bn, 0) not in user_keyed:
            for i in range(3):
                const_fc('pose.bones["%s"].location' % bn, i, st_loc[i])
            n_tr += 1
        if mode == 'QUATERNION':
            dp = 'pose.bones["%s"].rotation_quaternion' % bn
            if (dp, 0) not in user_keyed:
                for i in range(4):
                    const_fc(dp, i, st_rot[i])
                n_tr += 1
        elif mode != '':
            dp = 'pose.bones["%s"].rotation_euler' % bn
            if (dp, 0) not in user_keyed:
                for i in range(3):
                    const_fc(dp, i, st_rote[i])
                n_tr += 1
    for (bn, ci), v in sorted(cons_snap.items()):
        dp = 'pose.bones["%s"].constraints[%d].influence' % (bn, ci)
        if (dp, 0) not in user_keyed:
            const_fc(dp, 0, v)
            n_inf += 1

    track = ad.nla_tracks.new()
    track.name = RESTORE_ACTION_NAME
    track.mute = False
    strip = track.strips.new(RESTORE_ACTION_NAME, 1, act)
    strip.action_slot = slot
    strip.frame_start = 1.0
    strip.frame_end = last_t + 9999.0
    print('GEM-X retarget: added always-on "%s" track pinning %d transform '
          'channel group(s) and %d constraint influence(s) at their pristine values '
          '(keeps your clips bit-identical after you have scrubbed the mocap; '
          'leave it unmuted)' % (RESTORE_ACTION_NAME, n_tr, n_inf))
    return track


def reset_stored_pose(target):
    """Undo scrub contamination: copy every constant pinned by the 'GEM-X Restore'
    action back into the stored pose and constraint influences, then restore the
    pristine values of the channels your clips share with the mocap (finger-curl
    sliders, IK_FK switches) from the sidecar stored on the armature.

    Scrubbing the mocap soloed flushes evaluated values into stored pose (and the
    mocap's keys into stored influences/props). The restore track hides that in
    delivered state, but if you SOLO one of your own clips the restore track is
    muted by the exclusive solo and unkeyed bones would read the contaminated
    stored state. Run this once after scrubbing (or any time limbs look frozen)
    and every clip plays clean again until the next mocap scrub."""
    ra = bpy.data.actions.get(RESTORE_ACTION_NAME)
    if ra is None:
        raise RuntimeError('No "%s" action found - import a take first.' % RESTORE_ACTION_NAME)
    trs = {}
    infl = []
    for fc in _action_fcurves(ra):
        v = fc.keyframe_points[0].co[1]  # constants: both keys carry the same value
        m = _BONE_RE.match(fc.data_path)
        if m and m.group(2) in ('location', 'rotation_quaternion', 'rotation_euler'):
            trs.setdefault((m.group(1), m.group(2)), {})[fc.array_index] = v
        elif '.constraints[' in fc.data_path and fc.data_path.endswith('.influence'):
            infl.append((fc.data_path, v))
    n = 0
    for (bn, prop), comps in trs.items():
        pb = target.pose.bones.get(bn)
        if pb is None:
            continue
        arr = getattr(pb, prop)
        for i in sorted(comps):
            arr[i] = comps[i]
        n += len(comps)
    for dp, v in infl:
        m = re.match(r'^pose\.bones\["(.+?)"\]\.constraints\[(\d+)\]\.influence$', dp)
        pb = target.pose.bones.get(m.group(1))
        if pb is not None and int(m.group(2)) < len(pb.constraints):
            pb.constraints[int(m.group(2))].influence = v
            n += 1
    # sidecar: channels keyed by BOTH the mocap and a user clip are not pinned by
    # the restore track (pinning would override the clips); restore their
    # pre-import values directly.
    raw = target.get(PRISTINE_PROP)
    if raw:
        try:
            data = json.loads(raw)
        except Exception:
            data = {}
        for dp, comps in data.items():
            m = re.match(r'^pose\.bones\["(.+?)"\]\.(location|rotation_quaternion|rotation_euler|scale)$', dp)
            m2 = re.match(r'^pose\.bones\["(.+?)"\]\["(.+?)"\]$', dp)
            if m:
                pb = target.pose.bones.get(m.group(1))
                if pb is None:
                    continue
                arr = getattr(pb, m.group(2))
                for i in sorted(comps):
                    arr[i] = comps[i]
                    n += 1
            elif m2:
                pb = target.pose.bones.get(m2.group(1))
                if pb is None:
                    continue
                pb[m2.group(2)] = comps[0]
                n += 1
    return n


def _linear_expected(tpts, t):
    xs = [p[0] for p in tpts]
    j = bisect.bisect_left(xs, t)
    if j <= 0:
        return tpts[0][1]
    if j >= len(xs):
        return tpts[-1][1]
    (t0, y0), (t1, y1) = tpts[j - 1], tpts[j]
    return y0 + (y1 - y0) * (t - t0) / (t1 - t0)


class _TakeData:
    """The take's skeleton pose as a function of native time.

    The take action keys each bone's pose LOCALS (location/rotation_quaternion)
    relative to the take armature's rest hierarchy, so a bone's world matrix is
    parent_world @ K_b @ local(t) with K_b = the bone's rest parent-relative
    matrix (verified against the evaluated take: <3e-7). The retarget transfers
    pose locals only (object-level transforms are not copied), which for this
    skeleton equals the take's world pose up to the armature object offset -
    the same convention v1.4 produced, so roots and feet land where your old
    mocap clips have them."""

    def __init__(self, src_action, bone_map, take_arm_data):
        self.KP = {}
        names = set()
        for fc in _action_fcurves(src_action):
            m = _BONE_RE.match(fc.data_path)
            if not m:
                continue  # object-level channels are not retargeted
            bn, prop = m.group(1), m.group(2)
            if prop not in ('location', 'rotation_quaternion'):
                continue
            names.add(bn)
            self.KP[(bn, prop, fc.array_index)] = sorted(
                ((kp.co[0], kp.co[1]) for kp in fc.keyframe_points), key=lambda p: p[0])
        if not self.KP:
            raise RuntimeError('No mocap channels matched (bone map). Check the name map.')
        self.names = sorted(names)

        # quaternion sign continuity per bone (raw linear interp of 4 components;
        # Blender does not normalize after interpolation)
        for bn in self.names:
            if (bn, 'rotation_quaternion', 0) not in self.KP:
                continue
            comps = {i: self.KP[(bn, 'rotation_quaternion', i)] for i in range(4)}
            ts = [p[0] for p in comps[0]]
            vecs = [[comps[c][i][1] for c in range(4)] for i in range(len(ts))]
            for i in range(1, len(vecs)):
                if sum(a * b for a, b in zip(vecs[i - 1], vecs[i])) < 0:
                    vecs[i] = [-v for v in vecs[i]]
            for c in range(4):
                self.KP[(bn, 'rotation_quaternion', c)] = [(ts[i], vecs[i][c]) for i in range(len(ts))]

        if take_arm_data is None:
            raise RuntimeError('Could not load the take armature from the take file; '
                               'its rest hierarchy is needed to place the joints. '
                               'Re-export the take or check gltf-rig.json.')
        bones = take_arm_data.bones
        self.K = {}
        self.par = {}
        missing = []
        for bn in self.names:
            b = bones.get(bn)
            if b is None:
                missing.append(bn)
                continue
            p = b.parent
            self.K[bn] = ((p.matrix_local.inverted() @ b.matrix_local).to_4x4()
                          if p else b.matrix_local.to_4x4())
            self.par[bn] = p.name if p else None
        if missing:
            raise RuntimeError('Take action references bones missing from the take '
                               'armature: %s' % ', '.join(missing))
        orphans = [bn for bn in self.names
                   if self.par.get(bn) is not None and self.par[bn] not in self.K]
        if orphans:
            raise RuntimeError('Take skeleton has bones whose parent is not animated '
                               '(chain cannot be built): %s' % ', '.join(orphans))

        self.T2D = {bn: bone_map.get(bn, bn) for bn in self.names}
        self.x0 = min(t for pts in self.KP.values() for t, _y in pts)
        self.key_times = sorted({t for pts in self.KP.values() for t, _y in pts})

    def _interp(self, t, pts):
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        lo, hi = 0, len(pts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if pts[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (t0, v0), (t1, v1) = pts[lo], pts[hi]
        return v0 + (t - t0) / (t1 - t0) * (v1 - v0)

    def take_worlds(self, t):
        """World matrix per RIG deform bone name at native time t."""
        L = {}
        for nm in self.names:
            Mm = Matrix.Identity(4)
            if (nm, 'rotation_quaternion', 0) in self.KP:
                q = [self._interp(t, self.KP[(nm, 'rotation_quaternion', i)]) for i in range(4)]
                Mm = Quaternion(q).to_matrix().to_4x4()
            if (nm, 'location', 0) in self.KP:
                loc = [self._interp(t, self.KP[(nm, 'location', i)]) for i in range(3)]
                Mm = Matrix.Translation(Vector(loc)) @ Mm
            L[nm] = Mm
        WW = {}

        def calc(nm):
            if nm in WW:
                return WW[nm]
            p = self.par.get(nm)
            base = calc(p) if p else Matrix.Identity(4)
            m = base @ self.K[nm] @ L[nm]
            WW[nm] = m
            return m

        return {self.T2D[bn]: calc(bn) for bn in self.names}


class _ControlSolver:
    """Solves the rig's control bones for one take pose and records the
    resulting stored values.

    Placement convention (exact): a pose bone without self-constraints
    evaluates to world(c) = parent_world @ K_c @ basis(c), where K_c is the
    bone's rest parent-relative matrix (constant armature data). We store that
    as C0 and invert it to place a control at any target world matrix. The two
    IK-chain bones (thigh_ik, MCH-shin_ik) are additionally driven by the rig's
    own 2-bone IK solver; with a consistent closed-form pre-solve the solver
    confirms the pose with zero correction (verified), so the same convention
    holds for them as long as we start from the pre-solve.

    Leg mechanism: the active IK on MCH-shin_ik is a position-only, NO-POLE
    Jacobian solver over [thigh_ik, MCH-shin_ik] (the with-pole twin is muted
    by constant drivers - pole_vector has no effect on this rig). The solver
    starts from the current chain pose, so the bend side is whatever we start
    it from; each frame we pre-solve the exact 2-bone solution on the
    TAKE-KNEE side and let the rig confirm it. Rig leg lengths equal the take
    rest lengths, so the closed-form knee coincides with the take knee to
    solver tolerance whenever hip/ankle match. The IK target carries a
    heel-roll offset that only stays consistent when the DEFORM ankle lands on
    the take ankle, so foot_ik is converged on the measured deform-ankle error
    (with backtracking for stability near full extension).

    Arm mechanism: upperarm follows the shoulder->elbow DIRECTION via a damped
    track (its twist is the rig's null DOF - a convention residual of up to ~50
    deg on extreme frames, same as hand-keyed clips); forearm/hand copy their
    FK controls exactly, so those are set to the exact take joint transforms.

    Fingers: each master's scale.y drives the MCH curl drivers' rotation =
    (1 - scale.y) * pi via drivers; the mapping is exactly linear (measured),
    so scale.y follows the take's bend angle at the proximal finger joint."""

    BODY_CTRL = ('root', 'torso', 'hips', 'chest', 'neck', 'head',
                 'shoulder.L', 'shoulder.R')
    LEG_CTRL = ('thigh_ik', 'MCH-shin_ik', 'foot_ik', 'toe_ik',
                'thigh_fk', 'shin_fk', 'foot_fk', 'toe_fk')
    ARM_CTRL = ('upper_arm_fk', 'forearm_fk', 'hand_fk',
                'upper_arm_ik', 'hand_ik')
    RECORD_BONES = (BODY_CTRL
                    + tuple(n + '.L' for n in LEG_CTRL)
                    + tuple(n + '.R' for n in LEG_CTRL)
                    + tuple(n + '.L' for n in ARM_CTRL)
                    + tuple(n + '.R' for n in ARM_CTRL))
    FINGERS = []  # (master control bone, take deform joint at the base)
    for _suf in ('index', 'middle', 'ring', 'pinky', 'thumb'):
        for _side in ('L', 'R'):
            _prefix = '' if _suf == 'thumb' else 'f_'
            FINGERS.append(('%s%s.01_master.%s' % (_prefix, _suf, _side),
                            '%s_01_%s' % (_suf, _side.lower())))
    FINGER_MASTERS = tuple(m for m, _j in FINGERS)
    IK_FK_PROPS = (('thigh_parent.L', 0.0), ('thigh_parent.R', 0.0),
                   ('upper_arm_parent.L', 1.0), ('upper_arm_parent.R', 1.0))

    def __init__(self, arm):
        self.arm = arm
        self.sc = bpy.context.scene
        self.pb = arm.pose.bones
        missing = [c for c in self.RECORD_BONES + self.FINGER_MASTERS
                   + tuple(n for n, _v in self.IK_FK_PROPS) if c not in self.pb]
        if missing:
            raise RuntimeError('Your rig is missing control bone(s) the retarget '
                               'needs: %s. This add-on targets rigs with the '
                               'standard control layout (thigh_ik/foot_ik/'
                               'upper_arm_fk/... controls and finger masters).'
                               % ', '.join(missing))

        # pristine stored state (the file's pose before this import)
        self.SAVED = {b.name: b.matrix_basis.copy() for b in self.pb.values()}
        self.PROPS = {}
        for n, _v in self.IK_FK_PROPS:
            self.PROPS[n] = {k: self.pb[n][k] for k in self.pb[n].keys()
                             if not k.startswith('_')}
        self.sc.frame_set(1)

        # C0 per control from the pristine EVALUATED state (must be done with
        # the stored pose in its saved state): world(c) = Pw(c) @ C0(c) @ basis.
        # For bones without self-constraints this equals the rest parent-relative
        # matrix; for the IK-chain bones (thigh_ik, MCH-shin_ik) it bakes in the
        # constraint network's offset, which is what makes set_world exact for them.
        self.reset()
        bpy.context.view_layer.update()
        oe = self.arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mw = oe.matrix_world
        self.C0 = {}
        for c in self.RECORD_BONES + self.FINGER_MASTERS:
            Wc = (mw @ oe.pose.bones[c].matrix).to_4x4()
            p = self.pb[c].bone.parent
            Pw = (mw @ oe.pose.bones[p.name].matrix).to_4x4() if p else mw.copy()
            self.C0[c] = (Pw.inverted() @ Wc @ self.pb[c].matrix_basis.inverted()).to_4x4()

        # sanity-check the convention once on a nontrivial control
        self.set_world('upper_arm_fk.L',
                       Matrix.Translation(Vector((0.3, 0.2, 1.4)))
                       @ Matrix.Rotation(math.radians(20), 4, 'Z'))
        chk = self.eval_all(['upper_arm_fk.L'])['upper_arm_fk.L']
        if (chk.translation - Vector((0.3, 0.2, 1.4))).length > 1e-5:
            raise RuntimeError('Control placement self-check failed on your rig '
                               '(unexpected constraint network).')
        self.reset()

    # ---------- state helpers ----------
    def reset(self):
        for b in self.pb.values():
            b.matrix_basis = self.SAVED[b.name]
        for n, d in self.PROPS.items():
            for k, v in d.items():
                self.pb[n][k] = v
        self.sc.frame_set(1)

    def eval_all(self, names):
        bpy.context.view_layer.update()
        oe = self.arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return {n: (oe.matrix_world @ oe.pose.bones[n].matrix).to_4x4() for n in names}

    def parent_world(self, ctrl):
        p = self.pb[ctrl].bone.parent
        return self.eval_all([p.name])[p.name] if p else self.arm.matrix_world.copy()

    def set_world(self, ctrl, W):
        """EXACT: make ctrl's evaluated world == W (parent must be in final state)"""
        Pw = self.parent_world(ctrl)
        self.pb[ctrl].matrix_basis = self.C0[ctrl].inverted() @ Pw.inverted() @ W

    def set_world_rel(self, ctrl, d_world):
        """EXACT world-space translation delta (parent must be in final state)"""
        Wc = self.eval_all([ctrl])[ctrl]
        self.set_world(ctrl, Matrix.Translation(d_world) @ Wc)

    # ---------- small linear solver (n x n) ----------
    @staticmethod
    def _solve_lin(A, b):
        n = len(b)
        M = [list(row) + [b[i]] for i, row in enumerate(A)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            if abs(M[piv][col]) < 1e-12:
                continue
            M[col], M[piv] = M[piv], M[col]
            iv = M[col][col]
            for j in range(col, n + 1):
                M[col][j] /= iv
            for r in range(n):
                if r != col and abs(M[r][col]) > 1e-15:
                    f = M[r][col]
                    for j in range(col, n + 1):
                        M[r][j] -= f * M[col][j]
        return [M[i][n] for i in range(n)]

    @staticmethod
    def _axisangle(Mf, Mt):
        """axis-angle vector of rotation taking Mf to Mt (world frames)"""
        q = (Mt.to_3x3() @ Mf.to_3x3().inverted()).to_quaternion()
        ang = 2 * math.acos(min(1.0, abs(q.w)))
        if ang < 1e-9:
            return Vector((0, 0, 0))
        s = math.sin(ang / 2)
        return Vector((q.x, q.y, q.z)) / s * ang

    @staticmethod
    def _aa_to_matrix(v):
        """world rotation matrix from axis-angle vector (radians)"""
        if v.length < 1e-9:
            return Matrix.Identity(4)
        q = Quaternion(v.normalized(), v.length)
        return q.to_matrix().to_4x4()

    # ---------- spine solve ----------
    J4 = ('pelvis', 'spine_01', 'spine_02', 'spine_03')

    def _measure_gains(self):
        """per-frame gains: d(joint axis-angle)/d(control rotation) for hips &
        chest, per world axis"""
        G = {}
        for ctrl in ('hips', 'chest'):
            old = self.pb[ctrl].matrix_basis.copy()
            Wb = self.eval_all(list(self.J4) + [ctrl])
            tc = Wb[ctrl].translation
            for ax in ('X', 'Y', 'Z'):
                self.set_world(ctrl, Matrix.Translation(tc)
                               @ Matrix.Rotation(math.radians(2), 4, ax)
                               @ Matrix.Translation(-tc) @ Wb[ctrl])
                Wp = self.eval_all(list(self.J4))
                G[(ctrl, ax)] = [self._axisangle(Wb[j], Wp[j]) / math.radians(2)
                                 for j in self.J4]
            self.pb[ctrl].matrix_basis = old
        return G

    def solve_spine(self, TW):
        # 1) root closed-form: pelvis orientation + character placement
        P0 = self.eval_all(['root', 'pelvis'])
        Bp0 = P0['pelvis'].to_3x3()
        R_root = TW['pelvis'].to_3x3() @ Bp0.inverted()
        if R_root.determinant() < 0:
            R_root = R_root @ Matrix.Rotation(math.radians(180), 3, 'Z')
        self.set_world('root', Matrix.Translation(TW['root'].translation) @ R_root.to_4x4())
        # 2) torso location loop: pelvis position
        for _ in range(3):
            W = self.eval_all(['pelvis'])
            dp = TW['pelvis'].translation - W['pelvis'].translation
            if dp.length < 1e-4:
                break
            self.set_world_rel('torso', dp)
        # 3) hips+chest least squares on the 4 spine joints
        G = self._measure_gains()
        AXES = ('X', 'Y', 'Z')
        for _ in range(6):
            W = self.eval_all(list(self.J4))
            e = [self._axisangle(W[j], TW[j]) for j in self.J4]  # current->target, per joint
            def gcol(col):
                return G[('hips' if col < 3 else 'chest', AXES[col % 3])]
            A = [[0.0] * 6 for _ in range(6)]
            bb = [0.0] * 6
            for col in range(6):
                gc = gcol(col)
                for row in range(6):
                    gr = gcol(row)
                    A[col][row] = sum(gc[j].dot(gr[j]) for j in range(4))
                bb[col] = sum(e[j].dot(gc[j]) for j in range(4))
            d = self._solve_lin(A, bb)
            dh = Vector((d[0], d[1], d[2]))
            dc = Vector((d[3], d[4], d[5]))
            if max(dh.length, dc.length) < math.radians(0.3):
                break
            for v in (dh, dc):
                if v.length > math.radians(20):
                    v *= math.radians(20) / v.length
            Wh = self.eval_all(['hips', 'chest'])
            tc = Wh['hips'].translation
            self.set_world('hips', Matrix.Translation(tc) @ self._aa_to_matrix(dh)
                           @ Matrix.Translation(-tc) @ Wh['hips'])
            Wc2 = self.eval_all(['chest'])
            tc2 = Wc2['chest'].translation
            self.set_world('chest', Matrix.Translation(tc2) @ self._aa_to_matrix(dc)
                            @ Matrix.Translation(-tc2) @ Wc2['chest'])
        # 4) final pelvis position nudge
        W = self.eval_all(['pelvis'])
        dp = TW['pelvis'].translation - W['pelvis'].translation
        if dp.length > 1e-4:
            self.set_world_rel('torso', dp)

    # ---------- neck / head ----------
    def _rotate_to(self, ctrl, jname, TW, iters=5):
        for _ in range(iters):
            W = self.eval_all([ctrl, jname])
            dR = (TW[jname].to_3x3() @ W[jname].to_3x3().inverted()).to_4x4()
            q = dR.to_quaternion()
            ang = 2 * math.acos(min(1.0, abs(q.w)))
            if ang < math.radians(0.1):
                return
            tc = W[ctrl].translation
            self.set_world(ctrl, Matrix.Translation(tc) @ dR
                           @ Matrix.Translation(-tc) @ W[ctrl])

    def solve_neck_head(self, TW):
        self._rotate_to('neck', 'neck_01', TW)
        self._rotate_to('head', 'Head', TW)
        self._rotate_to('neck', 'neck_01', TW, iters=2)

    # ---------- shoulders ----------
    def place_shoulders(self, TW):
        self.set_world('shoulder.L', TW['clavicle_l'])
        self.set_world('shoulder.R', TW['clavicle_r'])

    # ---------- legs: IK mode ----------
    @staticmethod
    def _aim_matrix(pos, dirv):
        """world matrix at pos whose local +Y points along dirv (shortest arc from +Y)"""
        d = Vector(dirv)
        if d.length < 1e-9:
            return Matrix.Translation(pos)
        d.normalize()
        if d.dot(Vector((0, 1, 0))) < -0.99999:
            q = Quaternion(Vector((1, 0, 0)), math.pi)
        else:
            q = Vector((0, 1, 0)).rotation_difference(d)
        return Matrix.Translation(pos) @ q.to_matrix().to_4x4()

    def _track_with_roll(self, pos, dv, R_ref):
        """world matrix at pos aiming local +Y along dv, roll closest to R_ref"""
        d = Vector(dv)
        if d.length < 1e-9:
            return Matrix.Translation(pos)
        d.normalize()
        A_aim = self._aim_matrix(Vector((0, 0, 0)), d).to_3x3()
        M = A_aim.inverted() @ R_ref.to_3x3()
        th = math.atan2(-M[2][0], M[0][0])   # Ry: M[0][0]=cos, M[2][0]=-sin
        return Matrix.Translation(pos) @ (A_aim.to_4x4() @ Matrix.Rotation(th, 4, 'Y'))

    def place_leg(self, side, TW):
        S = side.upper()
        cr, ce, ct = 'thigh_ik.' + S, 'foot_ik.' + S, 'toe_ik.' + S
        nr, ne, nt = 'thigh_' + side, 'foot_' + side, 'ball_' + side
        H, A, B = TW[nr], TW[ne], TW[nt]
        L1 = self.pb[cr].bone.length
        L2 = self.pb['MCH-shin_ik.' + S].bone.length

        def set_closed_form(T):
            """exact 2-bone solution, knee on the TAKE side (fixes cold-start
            side selection)"""
            Hv = H.translation.copy()
            d = (T - Hv).length
            if d < 1e-6:
                return
            u = (T - Hv) / d
            a = (L1 * L1 - L2 * L2 + d * d) / (2 * d)
            K_take = TW['calf_' + side].translation.copy()
            if a >= L1 or d < (L2 - L1) - 1e-6:
                # at/over full extension, or span shorter than folded-chain reach:
                # straight/folded best-effort (h -> 0 smoothly; no boundary flicker)
                K = Hv + u * L1
            else:
                h = math.sqrt(max(0.0, L1 * L1 - a * a))
                off = K_take - Hv
                n = off - u * off.dot(u)
                if n.length < 1e-3:
                    n = Vector((0, -1, 0)) - u * Vector((0, -1, 0)).dot(u)
                n.normalize()
                K = Hv + u * a + n * h
            self.set_world(cr, self._track_with_roll(Hv, K - Hv, TW[nr].to_3x3()))
            self.set_world('MCH-shin_ik.' + S,
                           self._track_with_roll(K, T - K, TW['calf_' + side].to_3x3()))

        self.set_world(ce, A)
        for _outer in range(12):
            W = self.eval_all(['MCH-thigh_ik_target.' + S])
            T = W['MCH-thigh_ik_target.' + S].translation.copy()
            set_closed_form(T)
            # re-pin the hip anchor (deform thigh may lag the take hip)
            W = self.eval_all([nr, cr])
            d_r = H.translation - W[nr].translation
            if d_r.length > 2e-3:
                self.set_world(cr, Matrix.Translation(d_r) @ W[cr])
            # converge on the DEFORM ANKLE error (the IK target carries a heel-roll
            # offset and the foot-roll chain only stays consistent when the ankle
            # itself lands on A); backtracking keeps it stable near full extension
            # where the foot_ik->ankle gain > 1
            W = self.eval_all([ne])
            err = A.translation - W[ne].translation
            if err.length < 2e-3:
                break
            step = err.copy()
            for _bt in range(4):
                Wc = self.eval_all([ce])[ce]
                self.set_world(ce, Matrix.Translation(step) @ Wc)
                W2 = self.eval_all([ne])
                err2 = A.translation - W2[ne].translation
                if err2.length < 2e-3 or err2.length < err.length * 0.9:
                    break
                self.set_world(ce, Wc)  # undo
                step *= 0.5
            if step.length < 1e-4:
                break
        # toe: direct then refine against measured ball error
        self.set_world(ct, B)
        for _ in range(5):
            W = self.eval_all([nt, ct])
            d_t = B.translation - W[nt].translation
            if d_t.length < 2e-3:
                break
            R_fix = (B.to_3x3() @ W[nt].to_3x3().inverted()).to_4x4()
            tc = W[ct].translation
            self.set_world(ct, Matrix.Translation(d_t) @ Matrix.Translation(tc)
                           @ R_fix @ Matrix.Translation(-tc) @ W[ct])
        # FK flip safety: key the FK leg chain from the take joints so flipping
        # IK_FK to 1 keeps the mocap pose instead of collapsing to rest.
        for ctrl, jn in (('thigh_fk', 'thigh'), ('shin_fk', 'calf'),
                         ('foot_fk', 'foot'), ('toe_fk', 'ball')):
            self.set_world('%s.%s' % (ctrl, S), TW[jn + '_' + side])

    # ---------- arms: FK mode ----------
    def place_arm(self, side, TW):
        S = side.upper()
        sh, el, wr = TW['upperarm_' + side], TW['lowerarm_' + side], TW['hand_' + side]
        self.set_world('upper_arm_fk.' + S,
                       self._aim_matrix(sh.translation, el.translation - sh.translation))
        self.set_world('forearm_fk.' + S, el)
        self.set_world('hand_fk.' + S, wr)
        # IK targets at joint positions (inert in FK mode; keeps slider flips sane)
        self.set_world('upper_arm_ik.' + S, sh)
        self.set_world('hand_ik.' + S, wr)

    # ---------- fingers ----------
    def place_fingers(self, TW):
        for master, j1 in self.FINGERS:
            T = TW[j1]
            self.set_world(master, T)
            for _ in range(6):
                W = self.eval_all([j1, master])
                d = T.translation - W[j1].translation
                if d.length < 3e-3:
                    break
                R_fix = (T.to_3x3() @ W[j1].to_3x3().inverted()).to_4x4()
                tc = W[master].translation
                self.set_world(master, Matrix.Translation(d * 0.8)
                               @ Matrix.Translation(tc) @ R_fix
                               @ Matrix.Translation(-tc) @ W[master])
            # curl: the master's scale.y drives MCH-f_*.02/03_drv rotation =
            # (1-sy)*pi via drivers; measured exactly linear, so sy follows the
            # take's bend angle at j2.
            base, side = j1.rsplit('_', 1)           # 'index_01' , 'l'
            fname = base.rsplit('_', 1)[0]           # 'index' / 'thumb'
            v12 = (TW['%s_02_%s' % (fname, side)].translation - TW[j1].translation).normalized()
            v23 = (TW['%s_03_%s' % (fname, side)].translation
                   - TW['%s_02_%s' % (fname, side)].translation).normalized()
            sy = max(0.0, min(1.0, 1.0 - v12.angle(v23) / math.pi))
            sc = self.pb[master].scale.copy()
            self.pb[master].scale = (sc.x, sy, sc.z)

    # ---------- per-frame driver + recording ----------
    def solve_frame(self, TW, copy_root=True):
        self.reset()
        pb = self.pb
        for n, v in self.IK_FK_PROPS:
            pb[n]['IK_FK'] = v
        if not copy_root:
            TW = dict(TW)
            rest_t = self.SAVED['root'].matrix_basis.translation
            TW['root'] = Matrix.Translation(rest_t) @ TW['root']
        self.solve_spine(TW)
        self.solve_neck_head(TW)
        self.place_shoulders(TW)
        self.place_leg('l', TW)
        self.place_leg('r', TW)
        self.place_arm('l', TW)
        self.place_arm('r', TW)
        self.place_fingers(TW)

    def channel_list(self):
        ch = []
        for bn in self.RECORD_BONES + self.FINGER_MASTERS:
            b = self.pb[bn]
            ch += [(bn, 'location', i) for i in range(3)]
            if b.rotation_mode == 'QUATERNION':
                ch += [(bn, 'rotation_quaternion', i) for i in range(4)]
            else:
                ch += [(bn, 'rotation_euler', i) for i in range(3)]
        for bn in self.FINGER_MASTERS:
            ch += [(bn, 'scale', i) for i in range(3)]
        return ch

    def read_channels(self):
        out = {}
        for bn, prop, i in self.channel_list():
            out[(bn, prop, i)] = getattr(self.pb[bn], prop)[i]
        return out


def _ch_dp(bn, prop):
    """fcurve data_path for a pose-bone channel (dot form for built-in props,
    bracket form for custom properties)."""
    if prop in ('location', 'rotation_quaternion', 'rotation_euler', 'scale'):
        return 'pose.bones["%s"].%s' % (bn, prop)
    return 'pose.bones["%s"]["%s"]' % (bn, prop)


def _eval_channels(arm, frame, names):
    bpy.context.scene.frame_set(int(frame))
    oe = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    out = {}
    for bn in names:
        pb = oe.pose.bones[bn]
        out[bn] = (tuple(pb.location), tuple(pb.rotation_quaternion))
    return out


def _read_eval(oe_pb, prop, idx):
    if prop in ('location', 'rotation_quaternion', 'rotation_euler', 'scale'):
        return getattr(oe_pb, prop)[idx]
    return oe_pb[prop]  # custom property (e.g. IK_FK): scalar value


REQUIRED_DEFORM = ({'pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head',
                    'clavicle_l', 'clavicle_r',
                    'thigh_l', 'calf_l', 'foot_l', 'ball_l',
                    'thigh_r', 'calf_r', 'foot_r', 'ball_r',
                    'upperarm_l', 'lowerarm_l', 'hand_l',
                    'upperarm_r', 'lowerarm_r', 'hand_r'}
                   | {'%s_0%d_%s' % (s, i, d)
                      for s in ('thumb', 'index', 'middle', 'ring', 'pinky')
                      for i in (1, 2, 3) for d in ('l', 'r')})

# position tolerances for the "rig actually follows" self-check (m). Worst-case
# solver residuals measured on reference data: feet <8.5mm, knees <34mm
# (near-full-extension), spine_03/neck_01 up to ~5.5cm on extreme boundary
# frames; everything else <1.2cm. Head up to ~36mm on the take's boundary
# frames - a GEM-X head-tracking residual, not a retarget error (the rig plays
# back exactly what the solver placed). Knees: with the foot still on target,
# the knee is hypersensitive at extreme leg postures; measured 7.5cm at ~164 deg
# bend (walk take) and up to 10.7cm on a more dynamic capture (monkey-shit take:
# t=1289 knee 167.6 deg, foot at 99.4% of leg reach; t=967 deep 37.5 deg tuck at
# 91.2mm) - best-effort by nature there. Fingers: thumb tip up to ~4.5cm
# (single curl DOF vs a 3D take hand).
J_TOL = (('pelvis', 0.006), ('spine_01', 0.03), ('spine_02', 0.03),
         ('spine_03', 0.12), ('neck_01', 0.12), ('Head', 0.045),
         ('clavicle_l', 0.03), ('clavicle_r', 0.03),
         ('thigh_', 0.015), ('calf_', 0.12), ('foot_', 0.025), ('ball_', 0.03),
         ('upperarm_', 0.03), ('lowerarm_', 0.03), ('hand_', 0.03))
FING_TOL = 0.08


def apply_mocap(filepath, action_name=DEFAULT_ACTION_NAME, source_fps=30.0,
                copy_root=True, fit_frame_range=True, name_map_text=''):
    blend_path, take_dir = _resolve_take(filepath)
    target = _find_target_armature()
    target_bones = {b.name for b in target.data.bones}
    bone_map, map_label = _build_bone_map(take_dir, name_map_text)

    # Source fps: receipt.json (written by the app) wins; the field is fallback.
    fps = float(source_fps)
    if take_dir:
        receipt = os.path.join(take_dir, 'receipt.json')
        if os.path.isfile(receipt):
            try:
                rf = json.load(open(receipt, encoding='utf8')).get('fps')
                if rf:
                    fps = float(rf)
            except Exception as e:
                print('GEM-X retarget: could not read %s (%s); using %.0f fps' % (receipt, e, fps))
    factor = float(bpy.context.scene.render.fps) / fps

    armature_name = None
    rig_json = _find_rig_json(take_dir)
    if rig_json:
        try:
            armature_name = json.load(open(rig_json, encoding='utf8')).get('armature')
        except Exception:
            pass

    src_action, new_actions, new_objects, take_arm_data = _load_mocap_action(
        blend_path, armature_name)
    snap, cons_snap = _snap_armature(target)
    try:
        td = _TakeData(src_action, bone_map, take_arm_data)
        missing_deform = sorted(REQUIRED_DEFORM - set(td.T2D.values()))
        if missing_deform:
            raise RuntimeError('Your rig (or the name map) is missing deform '
                               'bone(s) the take provides: %s. Check the name '
                               'map setting.' % ', '.join(missing_deform))

        LAST_T = 1.0 + (td.key_times[-1] - td.x0) * factor
        base_frame = max(1, min(10, int(LAST_T)))

        # --- old-clip baseline BEFORE anything is added (must survive the
        #      whole import bit-for-bit) ---------------------------------------
        base_pref = [n for n in ('root', 'Head', 'upperarm_l', 'thigh_l', 'hand_l',
                                 'hips', 'thigh_ik.L', 'f_index.01_master.L')
                     if n in target_bones] or list(_ControlSolver.RECORD_BONES)[:5]
        baseline = _eval_channels(target, base_frame, base_pref)
        # that eval flushed delivered-state values into stored pose; undo it so
        # the solver snapshots the pristine state.
        _restore_armature(target, snap, cons_snap)

        # --- neutralize animation while solving: the rig must read only its
        #      stored (pristine) pose, or an active clip would fight the solve
        ad = target.animation_data
        if ad is None:
            ad = target.animation_data_create()
        orig_action = ad.action
        saved_mutes = [(t, t.mute) for t in ad.nla_tracks]
        ad.action = None
        for t, _m in saved_mutes:
            t.mute = True

        solver = _ControlSolver(target)
        ch_list = solver.channel_list()

        # channels the mocap keys that your clips ALSO key are not pinned by
        # the restore track (pinning would override your clips); remember their
        # pristine values now, before the solve loop touches stored pose.
        user_keyed = _user_keyed_channels(frozenset(new_actions))
        overlap = {}
        for bn, prop, idx in ch_list:
            if (_ch_dp(bn, prop), idx) not in user_keyed:
                continue
            v = snap[(bn, 'loc' if prop == 'location'
                      else 'rot' if prop == 'rotation_quaternion'
                      else 'rote' if prop == 'rotation_euler'
                      else 'scale')][idx]
            overlap.setdefault(_ch_dp(bn, prop), {})[idx] = float(v)
        for pn, _v in solver.IK_FK_PROPS:
            dp = _ch_dp(pn, 'IK_FK')
            if (dp, 0) in user_keyed:
                overlap.setdefault(dp, {})[0] = float(target.pose.bones[pn]['IK_FK'])

        # --- record: solve every take sample onto the controls ---------------
        t_start = time.time()
        rec = {}
        n_keys = len(td.key_times)
        for k, t_native in enumerate(td.key_times):
            s = 1.0 + (t_native - td.x0) * factor
            TW = td.take_worlds(t_native)
            solver.solve_frame(TW, copy_root=copy_root)
            vals = solver.read_channels()
            for key, v in vals.items():
                rec.setdefault(key, []).append((s, float(v)))
            if (k + 1) % 100 == 0 or k == n_keys - 1:
                print('GEM-X retarget: solving frame %d/%d (%.0f%%)' % (
                    k + 1, n_keys, 100.0 * (k + 1) / n_keys))

        # restore the animation state for the build/check phase
        ad.action = orig_action
        for t, m in saved_mutes:
            t.mute = m
        # the solve loop left the last frame's solution in stored pose; restore
        # the pristine state so the self-check plays back under exactly the
        # conditions the solver was verified under (non-keyed bones read their
        # pristine values, as they do during an interactive mocap scrub).
        _restore_armature(target, snap, cons_snap)
        print('GEM-X retarget: solved %d frames onto %d control bones in %.1fs' % (
            n_keys, len(_ControlSolver.RECORD_BONES) + len(_ControlSolver.FINGER_MASTERS),
            time.time() - t_start))

        # quaternion sign continuity on the recorded channels
        for bn in sorted({k[0] for k in rec if k[1] == 'rotation_quaternion'}):
            comps = {i: rec[(bn, 'rotation_quaternion', i)] for i in range(4)}
            ts = [p[0] for p in comps[0]]
            vecs = [[comps[c][i][1] for c in range(4)] for i in range(len(ts))]
            for i in range(1, len(vecs)):
                if sum(a * b for a, b in zip(vecs[i - 1], vecs[i])) < 0:
                    vecs[i] = [-v for v in vecs[i]]
            for c in range(4):
                rec[(bn, 'rotation_quaternion', c)] = [(ts[i], vecs[i][c]) for i in range(len(ts))]

        # IK_FK mode switches: legs play in IK mode, arms in FK mode (the rig's
        # slider defaults); constant over the clip.
        for pn, v in solver.IK_FK_PROPS:
            rec[(pn, 'IK_FK', 0)] = [(1.0, float(v)), (LAST_T, float(v))]

        # --- shadow every channel your plain action slot animates -----------------
        # NLA solo mutes the other NLA tracks but NOT the object's direct action
        # slot: any channel that slot keys and the mocap leaves unkeyed would leak
        # into mocap playback and displace the pose (measured up to ~9 cm on the
        # feet when your clip animates leg helper controls). The solver ran against
        # the pristine stored pose, so pinning those channels at their pristine
        # values keeps mocap playback independent of what the slot contains.
        if orig_action is not None:
            _shadow_transforms = ('location', 'rotation_quaternion',
                                  'rotation_euler', 'scale')
            for fc in _action_fcurves(orig_action):
                dp, idx = fc.data_path, fc.array_index
                m = re.match(r'^pose\.bones\["(.+?)"\]\.(\w+)$', dp)
                if m:
                    bn, prop = m.group(1), m.group(2)
                    if prop not in _shadow_transforms or bn not in target_bones:
                        continue
                    key = (bn, prop, idx)
                    if key in rec:
                        continue
                    which = ('loc' if prop == 'location' else
                             'rot' if prop == 'rotation_quaternion' else
                             'rote' if prop == 'rotation_euler' else 'scale')
                    v = float(snap[(bn, which)][idx])
                else:
                    m = re.match(r'^pose\.bones\["(.+?)"\]\["(.+?)"\]$', dp)
                    if not m or m.group(1) not in target_bones:
                        continue
                    bn, pname = m.group(1), m.group(2)
                    key = (bn, pname, idx)
                    if key in rec:
                        continue
                    try:
                        v = float(target.pose.bones[bn][pname])
                    except (KeyError, TypeError):
                        continue
                rec[key] = [(1.0, v), (LAST_T, v)]

        # --- build the action (layered layout; the only one NLA strips apply) --
        old_action = bpy.data.actions.get(action_name)
        restore_action = bpy.data.actions.get(RESTORE_ACTION_NAME)
        for nm in (action_name, RESTORE_ACTION_NAME):
            old_track = next((t for t in ad.nla_tracks if t.name == nm), None)
            if old_track is not None:
                ad.nla_tracks.remove(old_track)
        if old_action is not None:
            bpy.data.actions.remove(old_action)
        if restore_action is not None:
            bpy.data.actions.remove(restore_action)

        act, slot, bag = _new_action_with_slot(action_name, target.name)
        n_fcurves = 0
        for (bn, prop, idx), tpts in sorted(rec.items()):
            fc = bag.fcurves.new(data_path=_ch_dp(bn, prop), index=idx)
            fc.keyframe_points.add(len(tpts))
            for i, (t, y) in enumerate(tpts):
                fc.keyframe_points[i].co = (t, y)
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'  # required: default BEZIER keeps zero handles -> garbage
            n_fcurves += 1

        # --- NLA: new top track, MUTED by default so existing clips play
        #      exactly as before. The plain action slot is left untouched on
        #      purpose. SOLO the track to play the mocap. (Solo mutes the other
        #      NLA tracks but NOT the object's direct action slot - that is why
        #      the mocap keys every channel the slot animates, pinned at pristine
        #      values where the solver did not solve one.) ---------------------
        track = ad.nla_tracks.new()
        track.name = action_name
        track.mute = True
        strip = track.strips.new(action_name, 1, act)
        strip.action_slot = slot
        strip.frame_start = 1.0
        strip.frame_end = LAST_T

        # --- always-on restore track (top of the stack): pins every channel
        #      your clips do not animate at its pristine value, so that after
        #      you solo+scrub the mocap (which flushes evaluated values into
        #      stored pose) switching back to your clips is still bit-identical.
        _build_restore_track(target, ad, snap, cons_snap, LAST_T,
                             frozenset(new_actions) | {act})

        # --- self-check. Abort WITHOUT keeping anything on any mismatch:
        #      (a) mocap playback matches the written fcurve data (all keyed
        #          channels, sampled frames, raw value comparison);
        #      (b) the RIG ACTUALLY FOLLOWS: evaluated deform joints land at
        #          the take joint positions within tolerance (this is what
        #          v1.4 failed - it keyed deform bones directly and the
        #          constraint network ignored them);
        #      (c) the old-clip baseline is bit-identical afterwards;
        #      (d) FLUSH RECOVERY: after simulating a user solo+scrub of the
        #          mocap, delivered-state playback must STILL be bit-identical.
        ok = True
        worst = 0.0
        check_frames = sorted({int(f) for f in
                               (1, LAST_T * 0.25, LAST_T * 0.5, LAST_T * 0.75, LAST_T)
                               if 1 <= f <= LAST_T})

        # extend the frame range only for the probe: out-of-range solo evals
        # clamp oddly and would make check (a) unreliable.
        orig_frame_end = int(bpy.context.scene.frame_end)
        if int(math.ceil(LAST_T)) + 1 > orig_frame_end:
            bpy.context.scene.frame_end = int(math.ceil(LAST_T)) + 1

        track.is_solo = True
        for f in check_frames:
            bpy.context.scene.frame_set(int(f))
            oe = target.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mw2 = oe.matrix_world
            for (bn, prop, idx), tpts in rec.items():
                want = _linear_expected(tpts, float(f))
                got = _read_eval(oe.pose.bones[bn], prop, idx)
                err = abs(want - got)
                worst = max(worst, err)
                if err > 1e-4:
                    ok = False
                    print('GEM-X retarget self-check FAIL t=%d %s.%s[%d] want=%.6f got=%.6f' % (
                        f, bn, prop, idx, want, got))
            TWf = td.take_worlds(td.x0 + (f - 1) / factor)
            for jn, Mj in TWf.items():
                if jn == 'root' or jn not in target_bones:
                    continue
                Wj = mw2 @ oe.pose.bones[jn].matrix
                dt = (Wj.translation - Mj.translation).length
                if any(s in jn for s in ('_01_', '_02_', '_03_')):
                    tol = FING_TOL
                else:
                    tol = next((t for pre, t in J_TOL if jn == pre or jn.startswith(pre)), 0.03)
                if dt > tol:
                    ok = False
                    print('GEM-X retarget self-check FAIL follow t=%d %s: %.1fmm off (tol %.1fmm)' % (
                        f, jn, dt * 1000, tol * 1000))
        track.is_solo = False

        # undo the flushes from every evaluation above, then verify that the
        # delivered state (all your tracks as they were) plays bit-identically.
        _restore_armature(target, snap, cons_snap)
        again = _eval_channels(target, base_frame, base_pref)
        for bn in base_pref:
            if again[bn] != baseline[bn]:
                ok = False
                print('GEM-X retarget self-check FAIL baseline %s changed: before=%s after=%s' % (
                    bn, baseline[bn], again[bn]))
        # that verification eval flushed delivered-state values into original
        # data too; restore once more so the caller's stored pose is pristine.
        _restore_armature(target, snap, cons_snap)

        # (d) flush recovery: simulate the user soloing + scrubbing the mocap
        # and switching back. The scrub evaluations contaminate stored pose
        # exactly like an interactive session would; with the restore track
        # active, delivered-state playback must still be bit-identical.
        scrub_frames = sorted({f for f in (check_frames + [261, 289]) if 1 <= f <= LAST_T})
        track.is_solo = True
        for f in scrub_frames:
            bpy.context.scene.frame_set(int(f))
            target.evaluated_get(bpy.context.evaluated_depsgraph_get())
        track.is_solo = False
        flushed = _eval_channels(target, base_frame, base_pref)
        for bn in base_pref:
            if flushed[bn] != baseline[bn]:
                ok = False
                print('GEM-X retarget self-check FAIL post-scrub %s changed: before=%s after=%s' % (
                    bn, baseline[bn], flushed[bn]))
        # undo the contamination this simulation caused so the saved file is clean
        _restore_armature(target, snap, cons_snap)

        if not ok:
            for nm in (action_name, RESTORE_ACTION_NAME):
                t = next((t for t in ad.nla_tracks if t.name == nm), None)
                if t is not None:
                    ad.nla_tracks.remove(t)
            bpy.data.actions.remove(act)
            ra = bpy.data.actions.get(RESTORE_ACTION_NAME)
            if ra is not None:
                bpy.data.actions.remove(ra)
            raise RuntimeError('self-check failed (worst channel error %.3e); nothing was kept' % worst)

        # sidecar for Reset Stored Pose (channels shared with your clips)
        if overlap:
            target[PRISTINE_PROP] = json.dumps(overlap)
        elif PRISTINE_PROP in target.keys():
            del target[PRISTINE_PROP]

        if fit_frame_range:
            pass  # keep the extended range set above
        elif int(bpy.context.scene.frame_end) != orig_frame_end:
            bpy.context.scene.frame_end = orig_frame_end

        print('GEM-X retarget: recorded %d fcurves onto %d control bones + %d finger '
              'masters (%s, %.0f->%d fps, frames 1..%.1f). The pose propagates to your '
              'deform bones and mesh through the rig\'s own constraint network.' % (
                  n_fcurves, len(_ControlSolver.RECORD_BONES),
                  len(_ControlSolver.FINGER_MASTERS), map_label,
                  fps, bpy.context.scene.render.fps, LAST_T))
        print('GEM-X retarget: legs play in IK mode and arms in FK mode (your rig\'s '
              'slider defaults). Both leg control sets are keyed, so flipping legs to '
              'FK keeps the pose; flipping arms to IK may pick a different elbow side.')
        if overlap:
            print('GEM-X retarget: %d channel(s) shared with your clips (finger-curl / '
                  'IK_FK sliders) are not pinned by the restore track; their pre-import '
                  'values are stored on the armature and "Reset Stored Pose" restores '
                  'them after you scrub the mocap.' % len(overlap))
        print('GEM-X retarget: NLA track "%s" added MUTED - your existing clips play '
              'exactly as before. To watch the mocap, SOLO that track in the Dope Sheet '
              '/ Timeline (headphones button); solo again to switch back. The always-on '
              '"%s" track keeps your clips intact after you have scrubbed the mocap - '
              'leave it unmuted.' % (action_name, RESTORE_ACTION_NAME))
    except Exception:
        _restore_armature(target, snap, cons_snap)
        raise
    finally:
        for o in new_objects:  # the take armature object loaded for rest data
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except ReferenceError:
                pass
        if take_arm_data is not None:
            try:
                bpy.data.armatures.remove(take_arm_data)
            except (ReferenceError, RuntimeError):
                pass
        # Remove the loaded take action. Do not gate on users==0: Blender's
        # libraries.load tags appended blocks with a fake user, which would
        # otherwise leave the block (and its name) behind in the saved file.
        for a in new_actions:
            try:
                bpy.data.actions.remove(a)
            except RuntimeError as e:
                print('GEM-X retarget: could not remove loaded action %s (%d users): %s' % (
                    a.name, a.users, e))


class GEMX_OT_ImportMocapTake(bpy.types.Operator):
    bl_idname = 'import_scene.gemx_mocap_take'
    bl_label = 'GEM-X Mocap: pick the take\'s animation.blend'
    bl_description = ('In the file browser, open the folder RGB MoCap wrote for your take '
                      '(projects/<project>/characters/<id>/animation-<hash>/take-N/) and select '
                      'the file named animation.blend inside it. The motion is solved onto your '
                      'rig\'s CONTROL bones and imported as a new MUTED NLA track called '
                      '"GEM-X Retarget"; solo it to play, your existing animations are untouched.')

    # Blender 4.x requires annotation-style property declarations on operators.
    filepath: StringProperty(subtype='FILE_PATH', default='', description='The take folder\'s animation.blend file')
    filter_glob: StringProperty(default="*.blend", options={'HIDDEN'})
    action_name: StringProperty(default=DEFAULT_ACTION_NAME, description='Name of the action / NLA track to create/replace on your armature')
    source_fps: FloatProperty(default=30.0, min=1.0, max=240.0, description='Take fps; auto-read from receipt.json when available')
    copy_root: BoolProperty(default=True, description='Include the captured root path (your character walks/moves like in the video). Uncheck to keep it standing in place.')
    fit_frame_range: BoolProperty(default=True, description='Extend the scene frame end to cover the take (never shrinks it)')
    name_map: StringProperty(default='', description='Extra bone map "mocap name:rig name,..." overriding the auto map')

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            apply_mocap(self.filepath, self.action_name, self.source_fps,
                        self.copy_root, self.fit_frame_range, self.name_map)
        except RuntimeError as e:
            print('GEM-X retarget failed: %s' % e)
            self.report({'ERROR'}, 'GEM-X import failed: %s' % e)
            return {'CANCELLED'}
        self.report({'INFO'}, 'GEM-X mocap recorded onto your rig\'s controls - solo the "GEM-X Retarget" track to play it (details in the system console)')
        return {'FINISHED'}


class GEMX_OT_ResetStoredPose(bpy.types.Operator):
    bl_idname = 'armature.gemx_reset_stored_pose'
    bl_label = 'Reset Stored Pose'
    bl_description = ('Undo contamination from scrubbing the mocap: restores every bone '
                      'transform and constraint influence to its pre-import value, plus the '
                      'finger-curl / IK_FK slider values your clips share with the mocap, so '
                      'all your clips play clean again (needed if you solo one of your own '
                      'clips after having scrubbed the mocap)')

    def execute(self, context):
        arm = _find_target_armature()
        n = reset_stored_pose(arm)
        self.report({'INFO'}, 'GEM-X: restored %d stored channel(s) to their pre-import values' % n)
        return {'FINISHED'}


class GEMX_PT_Panel(bpy.types.Panel):
    bl_label = 'GEM-X Mocap'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GEM-X'

    def draw(self, context):
        s = context.scene.gemx
        layout = self.layout
        box = layout.box()
        box.label(text='Import your RGB MoCap motion onto this rig', icon='IMPORT')
        box.label(text='1. In the app: film video -> add to project -> create mocap data')
        box.label(text='2. Here: click Import Take, open the take-N folder it wrote,')
        box.label(text='   and select the file animation.blend inside it.')
        box.label(text='3. The motion is recorded onto your rig\'s CONTROL bones:')
        box.label(text='   every bone gets editable keys in the Dope Sheet, and the')
        box.label(text='   rig\'s own FK/IK network drives the mesh like a hand-keyed clip.')
        box.label(text='4. Your animations are untouched: the import adds a MUTED')
        box.label(text='   "GEM-X Retarget" track on top of your NLA stack.')
        box.label(text='5. To watch the mocap: open the Dope Sheet (or Timeline),')
        box.label(text='   find "GEM-X Retarget" and click its SOLO button (the')
        box.label(text='   headphones icon). Click it again to switch back.')
        box.label(text='   Use solo, not un-mute: solo also silences your active')
        box.label(text='   clip so its root motion does not mix into the take.')
        box.label(text='6. Legs play in IK mode, arms in FK mode (your slider defaults).')
        box.label(text='   Both leg control sets are keyed, so flipping legs to FK keeps')
        box.label(text='   the pose; flipping arms to IK may pick a different elbow side.')
        box.label(text='7. A second track "GEM-X Restore" is added and left UNMUTED.')
        box.label(text='   It keeps your clips bit-identical after you have scrubbed')
        box.label(text='   the mocap; do not delete or mute it while the mocap exists.')
        row = box.row(align=True)
        op = row.operator(GEMX_OT_ImportMocapTake.bl_idname, text='Import Take...', icon='IMPORT')
        op.action_name = s.action_name
        op.source_fps = s.source_fps
        op.copy_root = s.copy_root
        op.fit_frame_range = s.fit_frame_range
        op.name_map = s.name_map
        box.operator(GEMX_OT_ResetStoredPose.bl_idname, icon='RESTORE')
        box.label(text='   If limbs look frozen after you soloed one of your own clips,')
        box.label(text='   click this once - it restores every stored bone value.')
        box = layout.box()
        box.label(text='Settings (defaults work)')
        box.prop(s, 'action_name')
        box.prop(s, 'copy_root')
        box.prop(s, 'source_fps')
        box.prop(s, 'fit_frame_range')
        box.prop(s, 'name_map')


class GEMXSettings(bpy.types.PropertyGroup):
    action_name: StringProperty(default=DEFAULT_ACTION_NAME)
    copy_root: BoolProperty(default=True)
    source_fps: FloatProperty(default=30.0, min=1.0, max=240.0)
    fit_frame_range: BoolProperty(default=True)
    name_map: StringProperty()


def _menu_func(self, context):
    self.layout.operator(GEMX_OT_ImportMocapTake.bl_idname, text='GEM-X Mocap Take (animation.blend)')


classes = (GEMX_OT_ImportMocapTake, GEMX_OT_ResetStoredPose, GEMXSettings, GEMX_PT_Panel)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.gemx = PointerProperty(type=GEMXSettings)
    menu = getattr(bpy.types, 'TOPBAR_MT_file_import', None)
    if menu is not None:
        try:
            menu.append(_menu_func)
        except (AttributeError, TypeError):
            pass  # very old Blender without the topbar import menu


def unregister():
    menu = getattr(bpy.types, 'TOPBAR_MT_file_import', None)
    if menu is not None:
        try:
            menu.remove(_menu_func)
        except (AttributeError, TypeError, ValueError):
            pass
    del bpy.types.Scene.gemx
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == '__main__':
    register()

