# 2. The world and the robot

Units are metres and degrees. One frame for everything, the **arm frame**: origin at the arm's
base plate, x forward (from the arm toward the workspace), y to its left, z up. The robot does not
move, so the frame holds for the whole episode. The table (or the floor) the robot works on lies
close to z = 0; measure it rather than assume it.

The robot:
- One arm with a parallel gripper on a fixed base: nothing drives, and what the arm cannot reach
  from where it stands stays out of reach.
- Two cameras. **agentview** stands across the workspace from the robot, facing it and looking down
  at the table: the top of its picture is the robot's side, and the robot's left (+y) is on the
  picture's right. The arm hides what is behind it in that view. **wrist** sits on the hand,
  looking where the fingers point; with the hand pointing straight down at yaw 0, up in its picture
  is +x and right is -y. Pictures are 512 x 512. Both cameras also give a depth picture, so
  outlines measure in 3-D directly (section 4).
- Pixels are (x, y) = (column, row) from the top-left corner. Every tool that takes or gives
  pixels uses this order.
- The instructions say left, right, front and back as a person sees the scene from the agentview
  camera, facing the robot: "left" is the left of the agentview picture, which is the robot's right
  (-y); "right" is +y; "front" is the side nearer that camera (+x), "back" the side nearer the
  robot (-x).

The grasp point and the gripper's angles:
- Motions drive the arm's **grasp point**: the middle between the finger pads. The fingertips
  reach about 1 cm beyond it, so pointing straight down it cannot go lower than about 1 cm above
  the surface under it.
- Orientation is three angles. `pitch`: 0 points level, 90 straight down, -90 straight up. `yaw`:
  the heading of the pointing direction, 0 along +x (away from the arm), +90 along +y (to the
  left). `roll` turns the fingers about the pointing direction, + clockwise seen from behind the
  hand. At roll 0 the fingers close along the horizontal line across the pointing direction.
- Pointing straight down, `yaw` alone sets how the fingers lie: at yaw 0 they close along y, at
  yaw 90 along x; in general across the heading `yaw`. Within 10 degrees of straight down, results
  print the angles this way: heading as `yaw`, `roll` 0.
- A pitch past 90 tips the pointing direction on over, back toward where the yaw comes from (pitch
  120 = 30 degrees past straight down). The same hand can be written two ways (pitch p, yaw y, roll
  r is pitch 180 - p, yaw y + 180, roll r + 180): results print the way nearer what you asked.
- The task card gives the start pose. Angles you leave out of a motion keep the ones you last
  asked for (after `home()`, the start pose's pitch and yaw), not where a contact or a reach limit
  left the hand. `roll` stays 0 until you ask for another.

Reach: the arm reaches from its shoulder, about a third of a metre above the base plate. Far
corners of the workspace, points close to the base and low points far away are hard to reach, and
far from the shoulder the hand is less exact. `robot.goto(..., dry_run=True)` says whether a pose
is reachable, without moving anything; when one is not, ask for another pitch, height or approach
direction.

## Robot Physical Construction, Kinematics & Camera Geometry (Franka Panda)

Use these exact hardware dimensions (all in the arm frame, origin at `robot0_base` on the `-x` table edge, table surface at `z ≈ 0`) to plan valid, single-pass motions without blind trial-and-error:

1. **7-DoF Serial Arm Skeleton & Joint Positions (at start pose)**:
   - **Base pedestal (`link0`)**: fixed at `(0.000, 0.000, 0.000)`.
   - **Shoulder (`J1` yaw `[-166°, +166°]`, `J2` pitch `[-101°, +101°]`)**: anchored at `(0.000, 0.000, 0.333)` (`33.3 cm` above base/table).
   - **Upper arm (`link1 -> link3`, length `31.6 cm`, `J3` roll `[-166°, +166°]`)**: angles slightly back at start to `(-0.051, 0.000, 0.645)`.
   - **Elbow (`J4` pitch `[-176°, -4°]`, radial offset `+8.25 cm`)**: at start `(0.031, 0.000, 0.658)`. Because `J4` is strictly negative (`<= -4°`), the elbow bends downward/forward only and locks into a straight-arm singularity if stretched near `0°`.
   - **Forearm (`link4 -> link5/6`, length `38.4 cm`, `J5` roll `[-166°, +166°]`, `J6` pitch `[-1°, +215°]`)**: wrist center at start `(0.375, 0.000, 0.469)`.
   - **Wrist flange (`link7`, radial offset `+8.8 cm`, `J7` roll `[-166°, +166°]`)**: at start `(0.463, 0.000, 0.464)`.
   - **Overall silhouette & clearance**: Upper/forearm links are `~10 cm` diameter; the bulky hand palm (`~20 cm` wide along the finger-closing axis × `7 cm` thick) sits **`9.7 cm` behind the grasp point (TCP)** along the approach axis (`z_palm = z_tcp + 0.097 m` when pointing straight down). Leave `>= 10 cm` clearance for the palm/wrist housing around tall objects, cabinet frames, and drawers.

2. **Kinematic Reach Envelope (from `31.6 + 38.4 = 70.0 cm` shoulder-to-wrist reach)**:
   - The wrist (`link6`) must stay within `~0.68 m` of the shoulder `(0, 0, 0.333)` to avoid straight-elbow failure.
   - **Pointing straight down (`pitch=90°`)**: comfortable TCP workspace is radius `0.30–0.75 m` from shoulder (roughly `x ∈ [0.30, 0.78] m`, `|y| <= 0.42 m`).
   - **Pointing level/horizontally (`pitch=0°`)**: hand+flange extends `~19.5 cm` horizontally, so comfortable TCP radius shrinks to `~0.25–0.65 m` from shoulder. If a horizontal target near `x >= 0.62 m` or low `z` hits straight-elbow limit, tilt `pitch` (`30°–60°`) or approach from a nearer angle instead of repeating unreachable poses.

3. **Parallel Gripper Dimensions (Franka Hand)**:
   - **Max jaw gap (`grip=1.0`)**: **`8.0 cm`** between inner pad faces (`±4.0 cm` from TCP along the finger-closing axis: `±y` at `yaw=0°`, `±x` at `yaw=90°`).
   - **Finger pads & overhang**: rubber pads are `1.6 cm × 1.6 cm` (`0.8 cm` thick); fingers extend `5.6 cm` from the palm, and fingertips protrude **`1.1 cm` beyond TCP** (so pointing straight down, keep TCP `z >= z_table + 0.015 m`).
   - **Physical fit constraint**:
     - Solid objects narrower than `~7.0 cm` fit **between** the two pads (center grasp, `yaw` aligned so fingers close across the narrower axis).
     - Any hollow/wide object wider than **`7.5 cm`** (e.g. a `9–10 cm` bowl or mug) **physically cannot fit between the `8.0 cm` jaws**—closing at the center will either hit the outer wall or close empty inside the hollow cavity. To pick up a wide hollow container, place TCP directly on **one side wall / rim** (offset from center by `radius - 0.008 m` along the closing axis, with `z` about `1.5–2.0 cm` below the rim top) so one finger enters inside and one stays outside, pinching the rim wall. Remember to apply the opposite offset when placing the object's center onto a target.

4. **Exact Camera Mounting Positions, Look Directions & Optics**:
   - **`agentview` (fixed external camera)**: mounted at `(1.319, 0.000, 0.698) m` on the `+x` side across the table, looking back along `(-0.778, 0.000, -0.628)` (`38.9°` downward toward table center), **`45.0° × 45.0°` FOV** (`512 × 512 px`, `~1.6 mm/px` at table surface). Because it looks from `+x` toward `-x`, the arm and hand can occlude items directly behind the hand (smaller `x`).
   - **`wrist` (moving eye-in-hand camera)**: mounted rigidly on the hand housing **`+5.5 cm` ahead of the hand axis (`+x` at `yaw=0°`) and `+9.4 cm` behind/above TCP** (at start pose: `(0.507, 0.000, 0.355) m` while TCP is `(0.452, 0.000, 0.261) m`), looking parallel to the fingers (`(-0.057, 0, -0.998)` at `pitch=90°`), wide **`75.0° × 75.0°` FOV** (`512 × 512 px`). Due to the `+5.5 cm` camera offset, the fingertips sit near the bottom of the wrist image and the image center lies slightly forward of TCP.

## Execution Continuity Across Fast & Thinking Turns
- Your prior thinking notes are preserved inside past assistant messages wrapped in `[Thinking]...[/Thinking]` so you always retain your geometric analysis and multi-step plan across turns and camera views.
- On fast execution turns, follow the plan already computed in earlier `[Thinking]` blocks and call the `python` tool directly — do not output `[Thinking]` tags yourself.
