# GEM-X mocap retarget import (standalone Blender script)
#
# Merges a GEM-X motion capture animation (exported by RGB MoCap in the old
# "retarget" GLB mode: one armature + one mocap animation, character bone
# names) into your own character file.
#
# Usage (Blender 3.x/4.x):
#   1. File > Import > glTF 2.0 (.glb/.gltf)  -> open YOUR character GLB.
#      (Any fps is fine: the mocap keeps its real duration either way.)
#   2. Select your armature in the outliner (or just make it the active object).
#   3. File > Import > GEM-X Mocap Animation (GLB) -> pick the mocap GLB
#      exported from RGB MoCap.
#
# Result: a new action named "GEM-X Retarget" on your armature, keyed only on
# bones whose names match the mocap rig. Your existing rig, meshes and
# animations are left untouched (the new action simply becomes active so you
# can play it). The mocap file is imported temporarily and removed again;
# nothing from it except the motion is kept.
#
# Notes:
#   - Bone matching is by exact name. If your rig uses different names, add
#     entries to NAME_MAP below (mocap name -> your bone name).
#   - The mocap was captured at 30 fps; keyframes are placed on the current
#     scene frame rate, so playback speed is correct at any fps.
#   - Root translation is skipped by default (set COPY_ROOT = True to copy it);
#     this keeps your character in place regardless of origin differences.

import bpy
from bpy.props import StringProperty
import re

NAME_MAP = {
    # 'mocap bone name': 'your bone name',
}

ACTION_NAME = 'GEM-X Retarget'

# Set True to also copy the mocap's root translation onto your armature object.
# Default False keeps your character standing where it is (rotations only).
COPY_ROOT = False

_BONE_RE = re.compile(r'^pose\.bones\["(.+?)"\]\.(\w+)$')


def _find_target_armature():
    active = bpy.context.view_layer.objects.active
    if active is not None and active.type == 'ARMATURE':
        return active
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    if len(arms) == 1:
        return arms[0]
    if not arms:
        raise RuntimeError('No armature found. Import your character GLB first, then select its armature.')
    names = ', '.join(sorted(o.name for o in arms))
    raise RuntimeError('Multiple armatures present (%s). Select the one to retarget and retry.' % names)


def _pick_action(arm, pre_existing):
    """Choose which action of the imported mocap armature to copy."""
    candidates = []
    if arm.animation_data is not None:
        if arm.animation_data.action is not None:
            candidates.append(arm.animation_data.action)
        for track in arm.animation_data.nla_tracks:
            for strip in track.strips:
                if strip.action is not None and strip.action not in candidates:
                    candidates.append(strip.action)
    # Also catch actions created by the import that are not attached to the
    # armature (loose blocks), e.g. when the file holds many animations.
    for act in bpy.data.actions:
        if act not in pre_existing and act not in candidates:
            candidates.append(act)
    if not candidates:
        raise RuntimeError('The mocap file has no animation on its armature.')
    for act in candidates:
        if act.name.split('.')[0] == ACTION_NAME:
            return act
    if len(candidates) == 1:
        return candidates[0]
    print('GEM-X retarget: using action "%s" (others in file: %s)' % (
        candidates[0].name, ', '.join(a.name for a in candidates[1:])))
    return candidates[0]


def _resolve(src_fc):
    """Return (match_key, target_data_path); match_key is a bone name, None for
    object-level channels, or the string 'SKIP'."""
    m = _BONE_RE.match(src_fc.data_path)
    if m:
        bone_name = NAME_MAP.get(m.group(1), m.group(1))
        return bone_name, 'pose.bones["%s"].%s' % (bone_name, m.group(2))
    # Object-level channel (e.g. root translation on the armature object).
    if src_fc.data_path in ('location', 'rotation_euler', 'rotation_quaternion', 'scale'):
        return None, src_fc.data_path
    return 'SKIP', src_fc.data_path


def apply_mocap(filepath):
    target = _find_target_armature()
    target_bones = {b.name: b for b in target.data.bones}

    before = set(bpy.data.objects)
    before_actions = set(bpy.data.actions)
    # disable_bone_shape: Blender 4.x otherwise drops an icosphere placeholder
    # into the scene for every imported armature.
    bpy.ops.import_scene.gltf(filepath=filepath, disable_bone_shape=True)
    new_objects = [o for o in set(bpy.data.objects) - before]
    mocap_arms = [o for o in new_objects if o.type == 'ARMATURE']
    src_actions = set()
    target_action = None
    rename_target = False
    try:
        if not mocap_arms:
            raise RuntimeError('No armature found in the mocap file.')
        src_arm = mocap_arms[0]
        src_action = _pick_action(src_arm, before_actions)
        # Every action the import attached to this armature is a fresh data
        # block; collect them so cleanup can remove them (slots are populated
        # lazily by the depsgraph, so read them off the object directly).
        if src_arm.animation_data is not None:
            if src_arm.animation_data.action is not None:
                src_actions.add(src_arm.animation_data.action)
            for track in src_arm.animation_data.nla_tracks:
                for strip in track.strips:
                    if strip.action is not None:
                        src_actions.add(strip.action)

        # Reuse a pre-existing action of the same name (re-run in the same
        # session), but never a block created by this import: when the mocap
        # file itself contains an action with our name (combined exports do),
        # reusing it would make source and target the same block.
        target_action = bpy.data.actions.get(ACTION_NAME)
        if target_action is not None and target_action in src_actions:
            target_action = None
        if target_action is None:
            target_action = bpy.data.actions.new(ACTION_NAME + ' (import)')
            rename_target = True
        else:
            for fc in list(target_action.fcurves):
                target_action.fcurves.remove(fc)

        matched, unmatched, skipped, root_seen = 0, set(), set(), False
        for src_fc in src_action.fcurves:
            key, data_path = _resolve(src_fc)
            if key == 'SKIP':
                skipped.add(data_path)
                continue
            if key is None and not COPY_ROOT:
                root_seen = True
                continue
            if key is not None and key not in target_bones:
                unmatched.add(key)
                continue
            tgt_fc = target_action.fcurves.new(data_path, index=src_fc.array_index)
            n = len(src_fc.keyframe_points)
            tgt_fc.keyframe_points.add(n)
            for i, kp in enumerate(src_fc.keyframe_points):
                k = tgt_fc.keyframe_points[i]
                k.co = (kp.co[0], kp.co[1])
                k.interpolation = kp.interpolation
                if kp.interpolation == 'BEZIER':
                    k.handle_left = kp.handle_left
                    k.handle_right = kp.handle_right
            matched += 1

        if target.animation_data is None:
            target.animation_data_create()
        target.animation_data.action = target_action

        print('GEM-X retarget: %d fcurves copied onto %s (action "%s")' % (
            matched, target.name, ACTION_NAME))
        if unmatched:
            print('GEM-X retarget: %d bones in mocap not found on your rig (skipped): %s' % (
                len(unmatched), ', '.join(sorted(unmatched))))
        if root_seen and not COPY_ROOT:
            print('GEM-X retarget: root translation skipped (set COPY_ROOT=True to include it)')
        if skipped:
            print('GEM-X retarget: unsupported channels skipped: %s' % ', '.join(sorted(skipped)))
    finally:
        for o in new_objects:
            data = getattr(o, 'data', None)
            coll_name = {'MESH': 'meshes', 'ARMATURE': 'armatures',
                         'LIGHT': 'lights', 'CAMERA': 'cameras'}.get(o.type)
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except ReferenceError:
                continue
            if data is not None and coll_name and data.users == 0:
                try:
                    getattr(bpy.data, coll_name).remove(data)
                except RuntimeError:
                    pass
        for act in src_actions:
            if act.users == 0:
                bpy.data.actions.remove(act)
        if rename_target and target_action is not None and target_action.name != ACTION_NAME:
            try:
                target_action.name = ACTION_NAME
            except RuntimeError:
                print('GEM-X retarget: could not rename action to "%s" (name in use)' % ACTION_NAME)


class GEMX_OT_ImportMocap(bpy.types.Operator):
    bl_idname = "import_scene.gemx_mocap_glb"
    bl_label = "GEM-X Mocap Animation (GLB)"
    bl_description = ("Import a GEM-X mocap GLB from RGB MoCap and retarget it "
                      "onto the selected/active armature of the current scene")

    # Blender 4.x requires annotation-style property declarations on operators.
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.glb;*.gltf", options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            apply_mocap(self.filepath)
        except RuntimeError as e:
            print('GEM-X retarget failed: %s' % e)
            return {'CANCELLED'}
        return {'FINISHED'}


def _menu_func(self, context):
    self.layout.operator(GEMX_OT_ImportMocap.bl_idname, text="GEM-X Mocap Animation (GLB)")


def register():
    bpy.utils.register_class(GEMX_OT_ImportMocap)
    menu = bpy.types.TOPBAR_MT_file_import
    try:
        # Blender 4.x: append the function to the menu type directly.
        menu.append(_menu_func)
    except (AttributeError, TypeError):
        # Older Blender: use the menu registry.
        from bpy.utils import menu_registry
        menu_registry.append(menu, _menu_func)


def unregister():
    menu = bpy.types.TOPBAR_MT_file_import
    try:
        menu.remove(_menu_func)
    except (AttributeError, TypeError, ValueError):
        try:
            from bpy.utils import menu_registry
            menu_registry.remove(menu, _menu_func)
        except ImportError:
            pass
    bpy.utils.unregister_class(GEMX_OT_ImportMocap)


if __name__ == '__main__':
    register()
    print('GEM-X retarget import registered. Use File > Import > GEM-X Mocap Animation (GLB).')
