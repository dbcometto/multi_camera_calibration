# Temporal Pipeline Description
*For human use only*
**Not up to date**

The idea is to fit 2D splines to feature tracks in each camera feed, and compare them across cameras to calculate the timing offset.

*Design Philosophy*: Stateless functions, with the state maintained by the script.


## Overview
![Process Flowchart](images/flowchart.png)

**Pipeline Description:**
- *Track within each camera:* KLT tracking with a forward-backward check gives 2D point tracks on each camera's own clock.
- *Fit 2D spline per track:* a cubic spline per track allows sampling at fractional times for sub-frame offsets.
- *Associate tracks across cameras:* SIFT descriptors at keyframes along each track match the same point between cameras.
- *Pairwise offset scan:* for each camera pair, find the $\Delta_{ij}$ minimizing the epipolar distance between camera $i$'s points and camera $j$'s spline sampled at $k/f - \Delta$.
- *Least squares for offsets:* solve $s_j - s_i = \Delta_{ij}$ over all reliable pairs, with $s_0 = 0$.
- *Bundle adjust (optional):* jointly refine per-track 3D splines and per-camera offsets by minimizing reprojection error.



## Scenario

**Assumptions:**
- Known rigid rig
- Known intrinsics
- Some motion in rig or scene

**Flexibility**:
- Stationary or moving rig, moving or stationary scene (respectively)

**Offset Modeling**:

Currently done with a gaussian distribution, rounded to the nearest whole frame, held constant per camera.  Represented as $t_\text{local} = t_\text{true} + \Delta t$.



## Epipolar Geometry

![Epipolar Constraints](images/epipolar_splines.png)


**Geometry:**
- Pixel $x_i$ in camera $i$ back-projects to a ray, and the point $X$ could be anywhere along it (depth is ambiguous from one camera view).
- That ray and the two camera centers span a plane (the epipolar plane, shaded).
- The plane cuts a line through camera $j$'s image, so wherever $X$ is on the ray, it must appear somewhere on that line in camera $j$. Note that one pixel constrains the other view to a line, not a point.



**Timing Signal**
- At the correct timing offset, $x_i$ and $x_j$ see $X$ at the same instant, so $x_j$ lies on the epipolar line.
- At a wrong timing offset, $X$ has moved between the two observations, so $x_j$ drifts off the line.  We can use this deviation as a signal carrying timing information.
- Two blind spots: with a static rig, static points always lie on their lines, so they carry no timing signal. Motion that stays within the epipolar plane (e.g. directly towards one camera) slides $x_j$ along the line, so it also carries no signal.


### Example:
![Nonaligned Splines](images/nonaligned_splines.png)

![Aligned Splines](images/aligned_splines.png)







## Splines

Needed for sub-frame interpolation


