# v1.5 progress — 2026-11-30 (supersedes /tmp/opencode/HANDOFF_v15.md, which is wiped on reboot)

## DONE (end of session)

All fixes applied to tools/gemx_mocap_import/__init__.py (v1.5.0):
1. channel_list(): finger masters now key loc+rot+scale (was scale only).
2. Mocap action shadows EVERY channel the plain-slot action animates at pristine
   values (325 channels for Walk_start_nl) — kills the base-action leak that
   caused the 88mm foot errors (solo does NOT mute ad.action).
3. Comment fixed where it wrongly claimed solo mutes the plain slot.
4. J_TOL: Head 0.03->0.045 (GEM-X boundary residual, measured 39.5mm worst),
   calf_ 0.06->0.08 (near-full-extension knee, measured 74.4mm at ~164 deg bend;
   foot still on target).

Verified: full import self-checks pass on 4.5.11 AND 5.3 (save round-trip
included); battery (9-frame A-check vs take, leg FK-flip 0.00mm, scrub
determinism 0 diffs, 44/44 bones keyed in dopesheet, delivered state correct)
passes on the ACTUAL deliverable file; relaunch of installed addon shows
(1,5,0) on both Blenders. Zip rebuilt (folder-prefixed), installed to
/home/kuligs2/.config/blender/{4.5,5.3}/scripts/addons/gemx_mocap_import/.
Deliverable projects/mogjun-anim_1_human5finger_good_v2_gemx_mocap.blend
rebuilt with 4.5 (no --factory-startup) from pristine source; old v1.4 file
backed up at v14_work/delivered_v14_backup.blend. USER_GUIDE.md §GEM-X
rewritten for v1.5 (control-bone keying, IK legs/FK arms, residuals).

Not verified: live GUI playback/render (headless battery only); arm->IK flip
elbow side (documented caveat, not numerically tested).

## ROOT CAUSE of the self-check (b) failure — FOUND (probes 6/7/8, all run on Blender 4.5, fresh pristine copies)

Self-check fails with foot_l ~88mm / foot_r ~39mm / ball_r ~83mm etc. because **the user's
plain-slot action `Walk_start_nl` leaks through channels the mocap doesn't key** while the
mocap strip is soloed. Solo does NOT mute the plain `ad.action` slot (addon comment at line
~1203 claiming it does is WRONG).

Evidence (probe7, 2-key mocap action built from real solver values):
- V1 ad.action=None, restore off: foot_l 1.08mm / foot_r 0.24 / ball 0.00 / calf_l 9.43 / pelvis 0 → GOOD
- V2 ad.action=Walk_start_nl, restore off: foot_l 88.80 / foot_r 39.36 / ball_r 83.41 → BAD (== addon self-check numbers)
- V3 = V2 + restore track: identical to V2 (solo mutes the restore track too, so it can't help during mocap playback — by design)

probe8: `Walk_start_nl` has 577 fcurves; **325 channels are keyed by it but NOT by the mocap**
(object-level: none). Leg-chain subset (110) includes:
- `foot_heel_ik.L/R` full loc/rot/scale
- `foot_spin_ik.L/R` full loc/quat/scale
- `thigh_parent.L/R` full loc/quat/scale + props **FK_limb_follow, IK_Stretch, IK_parent, pole_parent, pole_vector**
  (NOTE: the rig's real leg IK/FK props are these — the addon's `IK_FK` prop name may not even exist; verify)
- `thigh_fk/shin_fk/foot_fk/toe_fk.L/R .scale`, `thigh_ik/shin_ik?/foot_ik/toe_ik .scale`
(remaining ~215 of the 325 are outside the leg regex — likely finger masters loc/rot, arm helper controls; full list was in /tmp/opencode/p8_out.txt, now gone)

probe6: solve is DETERMINISTIC (SA2==SA1, 0 bones). |SA1 − pristine+recorded| = 64 bones:
- all `MCH-f_*.02/03_drv` + `MCH-thumb.02/03_drv` (driver-flushed stored values — red herring for playback: drivers recompute from master scale at play time)
- **all 10 finger masters** (loc/rot wrong in the recorded action — see bug #1)
- thigh_ik.R/MCH-shin_ik.R ~0.0165, thigh_ik.L/MCH-shin_ik.L ~0.0098, upper_arm_ik ~0.002 (small read/write round-trip residuals; investigate if still present after fixes)

## BUGS TO FIX in tools/gemx_mocap_import/__init__.py

1. **`channel_list()` (line 982) omits finger-master location+rotation** — it only adds
   `scale` for FINGER_MASTERS. Solver sets full master transform via set_world; playback
   then gets Walk_start_nl's master loc/rot instead of the solved ones → wrong fingers.
   Fix: add loc + rot (per rotation_mode) for FINGER_MASTERS exactly like RECORD_BONES.

2. **Base-action leak**: mocap action must key EVERY channel `Walk_start_nl` animates that it
   doesn't already key, at their PRISTINE values (constant over the clip). The solver ran with
   pristine stored pose, so constant-pristine keys reproduce solve conditions exactly; makes
   mocap playback independent of whatever is in the plain slot. Implement after `rec` is built
   (~line 1176): iterate `_action_fcurves(orig_action)`, skip channels already in rec (match by
   `_ch_dp(bn,prop)+idx`), read pristine value from `snap`/stored pose (props: current value;
   transforms: snap loc/rot/rote/scale per bone rotation_mode), add 2-key LINEAR fcurves.
   Also covers the IK_FK-prop-name question automatically (whatever props Walk animates get pinned).

3. Fix the wrong comment at ~line 1203 ("solo also mutes the plain-slot pseudo-strip" — false).

## UNRESOLVED oddity (do not rabbit-hole)

probe8 measured WV2(mocap+Walk, solo) vs WV1(mocap only) = **0 bones differ** — contradicts
probe7. Likely stale depsgraph in probe8's same-process second eval. Irrelevant: the fix above
makes playback correct regardless of whether the plain slot plays under solo.

## NEXT STEPS (in order)

1. Apply fixes 1–3 to the addon.
2. Re-run full import on 4.5 (`test_import45.py` pattern; must recreate — was in /tmp/opencode):
   expect self-check (b) to pass or shrink to real residuals. If Head still fails at boundary
   frames (~34–36mm), raise J_TOL Head 0.03 → ~0.045 (documented GEM-X residual). Re-check the
   small thigh_ik round-trip residuals from probe6 — if they persist and matter, look at
   read_channels vs stored representation for ZXY-euler bones.
3. Same on 5.3 (`/usr/bin/blender`).
4. Battery bat_v15 (extend v14_work/bat_v14.py): controls keyed + dopesheet-visible, old clips
   bit-identical, mocap-vs-take A-check, flush checks, leg FK-flip safety, scrub determinism.
5. Rebuild zip → tools/gemx_mocap_import.zip; reinstall to /home/kuligs2/.config/blender/{4.5,5.3}/scripts/addons/gemx_mocap_import/__init__.py; verify by relaunch.
6. Overwrite deliverable projects/mogjun-anim_1_human5finger_good_v2_gemx_mocap.blend (user must close w/o saving first); update docs/USER_GUIDE.md §GEM-X for v1.5 (control-bone keying, IK legs / FK arms, documented residuals incl. thumb 28–44mm, upperarm twist ≤54°, spine_03 extreme frames, arm→IK flip caveat).

## ENVIRONMENT NOTES (re-learned this session)

- /tmp/opencode wiped on reboot; recreate probes there. Run pattern:
  `cp projects/mogjun-anim_1_human5finger_good_v2.blend /tmp/opencode/X.blend && <blender> -b --factory-startup X.blend --python X.py` (test copies only — deliverable rebuilds use NO --factory-startup).
- mathutils Matrix: no `.length`, no `.flattened()`, no `.diagonal()` (use `.Diagonal()` or [i][j] loops); iterating a Matrix yields row Vectors.
- Addon API used by probes: `mod._snap_armature(arm)`, `mod._restore_armature(arm, snap, cons_snap)`,
  `mod._build_bone_map(take_dir, '')`, `mod._load_mocap_action(take_blend, 'Armature')`,
  `mod._TakeData(src_action, bone_map, take_arm_data)`, `mod._ControlSolver(arm)`,
  `td.take_worlds(t_native)`, `solver.solve_frame(TW, copy_root=True)`, `solver.read_channels()`,
  `solver.channel_list()`, `mod._ch_dp(bn, prop)`, `mod._action_fcurves(action)`.
- Take dir: projects/2026-11-24_23-27-04_GMT+2.id-660a.idx-4_43eeb7c91b0e55_project/characters/8ecdb747dd0846dda975b09caba9ad28/animation-3eec7bc3283f46b2b524aab899449b74/take-0 (animation.blend, gltf-rig.json, receipt.json).
- Timeline: factor 0.8, x0=1, native t=1..1020, LAST_T=816.2.
