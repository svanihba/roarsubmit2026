"""Geometry and control for following a precomputed racing line.

Pure functions on numpy arrays, with no simulator dependency, so they can be
tested offline. Written for Python 3.8.

Conventions (taken from the organisers' starter code): positions are world
x, y in metres; yaw is in radians; a positive heading error (target to the
counter-clockwise side of the car's heading) needs a NEGATIVE steer command.
"""
import hashlib
import math
from typing import Dict, Optional, Tuple

import numpy as np

DEFAULT_PARAMS = {
    "wheelbase_m": 2.9,           # distance between axles used by the steering law
    "max_steer_rad": 0.96,        # wheel angle at steer command 1.0 (measured: about 55 degrees at racing speeds)
    "lookahead_min_m": 6.0,
    "lookahead_time_s": 0.35,     # look-ahead distance = speed * this, within min and max (0.25 weaves into the fence)
    "lookahead_max_m": 30.0,
    # A look-ahead of L metres cuts the entry of a corner of radius R by about L^2 / (8 R).
    # When positive, the look-ahead is shortened so that this stays under lookahead_cut_m. 0 = off.
    "lookahead_cut_m": 0.0,
    "launch_reverse_steps": 1,     # steps of "reverse" at the very start of the race (see submission.py)
    # The reverse step does not always take (real run 129: first motion at step 31 instead of 7).
    # If the car is still standing (under launch_stalled_mps) at step launch_retry_step, one more
    # reverse step is sent, and again every launch_retry_step steps, at most launch_retries times.
    # Never after launch_window_steps, never once the car has moved, never after a respawn.
    "launch_retries": 0,           # 0 = no retry (today's behaviour)
    "launch_retry_step": 8,        # a good launch is at 0.8 m/s by step 8
    "launch_stalled_mps": 0.5,
    "launch_window_steps": 60,
    "speed_preview_s": 0.1,       # the target speed is read this far ahead, to cover pedal lag
    "speed_lookahead_s": 0.3,     # the planned acceleration is measured over this much travel beyond that
    # Speed control. The wanted acceleration is speed_kp * (target - speed), and the
    # pedals come from the car's measured response (runs gce-05 and gce-08):
    #   full throttle gives        accel_max(v) = accel0 - accel_slope * v
    #   speed is held steady by    hold(v)      = hold_throttle0 + hold_throttle_slope * v
    #                              (about 0.65 at 20 m/s, 0.76 at 33, 0.87 at 46)
    #   closing the throttle gives coast(v)     = coast_decel0 + coast_decel_slope * v  of deceleration
    #                              (about 7.6 m/s^2 at 20 m/s, 11 at 46)
    # Between those points the response is taken as linear. The brake is only used
    # when closing the throttle is not enough.
    "speed_kp": 1.5,              # wanted acceleration per m/s of speed error
    "accel0": 4.65,               # refitted from two full runs (gce-16, gce-17): 4.65 - 0.0423 v ...
    "accel_slope": 0.0423,
    "scrub_gain": 0.0093,         # ... minus this times (sideways acceleration)^2: cornering costs drive
    "hold_throttle0": 0.48,
    "hold_throttle_slope": 0.0085,
    "coast_decel0": 5.0,
    "coast_decel_slope": 0.13,
    "brake_gain": 6.0,            # extra deceleration at full brake, beyond closing the throttle
    # Closing the throttle slows only the driven wheels and unsettles the car in a corner.
    # While cornering, the throttle is not allowed below a floor (a fraction of the
    # steady-speed throttle that grows with the planned sideways acceleration) and the
    # brake pedal, which acts on all four wheels, supplies the deceleration instead.
    "floor_full_at_accel": 10.0,  # planned sideways acceleration (m/s^2) at which the floor reaches its full value
    "floor_fraction": 0.8,        # full floor, as a fraction of the steady-speed throttle
    "brake_gain_floor": 6.0,      # deceleration added by full brake while the throttle is held (not yet measured; assumed as when lifted)
    "max_decel": 20.0,            # never ask for more deceleration than this (full brake gives about 11 + 0.13 v)
    "search_window": 60,          # line points searched ahead of the last known index
    "lost_distance_m": 15.0,      # beyond this from the line, search the whole line
    "recover_speed_mps": 8.0,     # speed limit while the car is pointing away from the line
    # In fast corners the car slides: it points up to 0.1 rad into the turn while drifting
    # outwards (run gce-09: on the outside of the line 98% of the time in corners, by up to 2 m).
    # Two corrections exist for that but are OFF: steering from the direction of travel
    # with a cross-track term made the car weave with growing swings from 30 m/s and
    # crash 71 times (run gce-13). They stay here, disabled, until an offline model
    # of the car's turning dynamics shows settings that are stable.
    # What does work is PREDICTING the slide instead of measuring it: in a steady corner
    # the car's travel direction lags its heading by slip_gain * (sideways acceleration),
    # and the sideways acceleration is known in advance from the line's curvature and the
    # speed. Being a prediction, not a feedback, it cannot start a weave.
    "slip_gain": 0.006,             # rad per m/s^2 of planned sideways acceleration (fitted car model: 0.0061)
    "slip_gain_cubic": 0.0,         # rad per (m/s^2)^3: extra slide as the tyres near their limit
    "course_min_speed_mps": 1.0e9,  # above this speed, steer from the direction of travel (1e9 = never)
    "crosstrack_gain": 0.0,         # extra wheel angle = atan(gain * sideways error / speed) ...
    "crosstrack_max_rad": 0.05,     # ... limited to this much
    # ---- Model-based steering (all OFF while steer_mode is 0) ----
    # steer_mode 0: pure pursuit as above.
    # steer_mode 1: steer for the line's own curvature (feedforward), plus a correction from how far
    #   the car's PREDICTED path misses the line a look-ahead distance ahead. The predicted path is
    #   the line's own shape carried from where the car is and the way it is travelling. On the line
    #   the correction is zero, so nothing cuts corners; off the line it acts like pure pursuit with
    #   look-ahead fb_time_s, which is the feedback loop already proven on the real car.
    # steer_mode 2: the same feedforward, with the correction chosen by simulating a small model of
    #   the car (sideways speed, yaw rate, wheel lag) over mpc_horizon_s and minimising the predicted
    #   distance from the line.
    "steer_mode": 0,
    "steer_dt_s": 0.05,             # control step, for differencing the yaw angle into a yaw rate
    "steer_lock_rad": 1.2217,       # wheel angle at full command at standstill (70 degrees) ...
    "steer_lock_kmh": (0.0, 20.0, 60.0, 120.0),   # ... scaled by this curve of speed (from the car's blueprint)
    "steer_lock_factor": (1.0, 0.9, 0.8, 0.7),
    # Wheel angle (as commanded, before the lock curve) = ff_length_m * curvature + ff_understeer * sideways accel
    # + ff_understeer_cubic * sideways accel^3. Real laps (runs 76, 92): the car is close to neutral with 3.1 m.
    "ff_length_m": 3.1,
    "ff_understeer": 0.0,           # rad per m/s^2
    "ff_understeer_cubic": 0.0,     # rad per (m/s^2)^3
    "ff_lead_s": 0.05,              # the curvature is read this far ahead in time, to cover the car's yaw lag ...
    "ff_lead_per_mps": 0.004,       # ... plus this much per m/s of speed (lag measured: 0.1 s at 15 m/s, 0.3 s at 40)
    "ff_lead_max_s": 0.35,
    "ff_smooth_m": 4.0,             # the line's curvature is averaged over this length
    "ff_curvature_from_yaw_rate": 0.0,   # 0..1: share of the feedforward curvature taken from the car's own yaw rate
    "fb_time_s": 0.7,               # look-ahead of the correction, seconds of travel ...
    "fb_min_m": 6.0,                # ... within these limits
    "fb_max_m": 60.0,
    "fb_gain": 3.0,                 # 1.0 = the gain of pure pursuit at that look-ahead
    "fb_yaw_damp": 0.0,             # 0..1: steer against yaw rate beyond what the line calls for
    "fb_max_curvature": 0.3,        # the correction is limited to this much curvature (1/m)
    # The slide is predicted from the line (slip_gain); near the limit the real slide is larger and a
    # look-ahead law steered from the heading then runs wide by (look-ahead x slide error). This share
    # of the difference between the measured and the predicted slide is added, smoothed over
    # fb_slip_smooth_s so that the fast part of the loop still works from the heading (steering
    # straight from the direction of travel weaved in run 13).
    "fb_slip_share": 0.0,
    "fb_slip_accel_cap": 27.0,      # the slide is predicted for at most this much sideways acceleration (m/s^2)
    "fb_slip_from_yaw_rate": 0.0,   # 0..1: predict the slide from the measured yaw rate instead of the planned curvature
    "fb_slip_smooth_s": 0.3,
    # Car model for steer_mode 2 (fitted to real laps, runs 76 and 92).
    "mpc_horizon_s": 0.7,           # 0.6 until run 146; 0.7 with mpc_cf 135000 slides less into the last corner
    "mpc_first_s": 0.15,            # predicted error counts from this time on
    "mpc_regular": 0.02,            # penalty on the correction, relative to the error terms (larger = gentler)
    "mpc_mass": 1845.0,
    "mpc_yaw_inertia": 3100.0,      # the collision hull's value; the fit to real laps gave 2,270 and tracked worse
    "mpc_wheelbase": 3.005,
    "mpc_front_share": 0.40,        # centre of mass to front axle, as a share of the wheelbase
    "mpc_cf": 135000.0,             # cornering stiffness, N/rad (fit to real laps: 146,900; 135,000 tracks better and is the "B2c" of runs 139-146)
    "mpc_cr": 94600.0,
    "mpc_steer_scale": 0.873,       # effective wheel angle per commanded wheel angle
    "mpc_wheel_lag_s": 0.05,
    "mpc_rate_up": 2.5,             # steering command rate limits, per second (run 94)
    "mpc_rate_down": 5.0,
    # Control steps assumed between sending a command and the car starting to act on it, beyond the
    # normal one. Real logs fit best with 0; assuming 1 costs nothing offline and keeps the law stable
    # with 0, 1 or 2 steps of real delay (assuming 0 fails at 2).
    "mpc_delay_steps": 1,
    "mpc_peak_accel": 27.0,         # sideways acceleration at which each axle saturates in the model (0 = linear tyres)
    # Refinements of the model, each off at 0. The first real runs (114 to 118) had them all off, with
    # mpc_yaw_inertia 2270 and mpc_peak_accel 29: 0.85 m at worst on run 92's line. The origin offset is the one that pays.
    "mpc_tyre_cubic": 0,            # 1: the simulator's own tyre curve, peak x (K - K^2/3 + K^3/27), K = stiffness x slip / peak, flat from K = 3
    "mpc_origin_behind_m": 0.336,   # the reported position is this far behind the centre of mass (0.336 m), while the velocity is the centre of mass's
    "mpc_track_m": 0.0,             # front track: the inner wheel takes the full angle, the outer one less (1.42 m)
    "mpc_use_accel": 0.0,           # 0..1: share of the measured forward acceleration carried through the prediction (braking zones)
    "mpc_brake_grip": 0.0,          # m/s^2: when positive, the model's peak grip shrinks under measured braking, peak x sqrt(1 - (decel / this)^2)
    # Slow integral of the sideways distance from the line (steer_mode 2): mpc_integral rad of wheel per metre
    # second, forgotten with time constant mpc_integral_leak_s, at most mpc_integral_max rad, above
    # mpc_integral_min_speed. It removes the steady offset the model leaves in long corners. 0 = off.
    "mpc_integral": 0.0,
    "mpc_integral_leak_s": 3.0,
    "mpc_integral_max": 0.01,
    "mpc_integral_min_speed": 20.0,
    "mpc_yaw_rate_lead": 0.0,
    # Steering settings by place: mpc_local = ((from, to, ((name, value), ...)), ...), distances along the line;
    # the first stretch containing the car's position wins, elsewhere mpc_global applies (same form, all
    # places). Empty = DEFAULT_PARAMS everywhere. Used to change the model (e.g. mpc_cr) except where a line
    # relies on the old tracking.
    # Once the model's tyres saturate (slides beyond about 28 degrees) the correction's denominator collapses and
    # the correction explodes (the crashes of runs 309 and P3-097a). mpc_regular_abs adds a fixed amount to the
    # denominator and mpc_correction_clip limits the correction (rad of wheel); 0 = off.
    "mpc_regular_abs": 0.0,
    "mpc_correction_clip": 0.0,
    "mpc_global": (),
    "mpc_local": (),       # 0..1: the differenced yaw rate is half a step old; extrapolate it by this share of its last change
    # ---- Braking to a point (OFF while brake_points is empty) ----
    # Each entry is (distance along the line in metres, speed in m/s): the car must pass that point at that
    # speed with the brake already released. Before each point the driver computes the latest speed curve
    # that still gets there (the "envelope"), braking as hard as the car can while straight and less as the
    # line starts to turn. It follows the envelope by sending, ahead of time, the pedals the envelope will
    # need (the pedals act late: in run 94 braking built up over 0.4 s, which loses as much speed as a dead
    # time of 0.2 s, and after release the car kept slowing for 0.35 s, again worth about 0.2 s), plus a
    # correction for the speed error. An entry may carry a third number: the slide limit (bp_slip_limit_deg) for that zone alone.
    # From the plan's own braking point to the given point this law replaces the speed controller;
    # at the point the speed controller takes over again.
    "brake_points": (),
    # bp_follow_plan 1: no points needed. Every stretch where the plan itself slows by bp_plan_min_drop or
    # more becomes a zone ending at the plan's slowest point, and the envelope is the plan's own speed
    # curve wherever the limits below allow its deceleration; where they do not, the envelope brakes
    # earlier. For plans whose corner speeds the car can really hold (the planner's tyre-model lines).
    "bp_follow_plan": 0,
    # Settings for single zones: ((from, to, ((name, value), ...)), ...) with from/to distances along the
    # line. A plan-following zone whose slowest point lies inside a stretch is built with those bp_
    # settings (usage, slide limit, ...) and driven with them (leads, gains). Empty = the same everywhere.
    "bp_zone_local": (),
    # bp_substep 1: the brake trigger is predicted one control step ahead. If the speed will meet the
    # envelope before the next step, braking starts now, its first command scaled by the share of the
    # step that lies after the crossing (so on average it starts when it should, not up to a step late).
    "bp_substep": 0,
    # Grip check (bp_gc_): on the first lap the car's slide angle (between its heading and its direction of
    # travel) is recorded wherever it turns at bp_gc_min_lat (m/s^2) or more inside each of bp_gc_windows (distances
    # along the line). Once, at bp_gc_decide_s (a straight), the median of each window is taken; if every window
    # has bp_gc_min_samples and the score is below bp_gc_slide_deg, the rest of the race uses
    # bp_gc_fast_local in place of bp_zone_local. Less grip makes the car slide more, so it keeps the reserve.
    # A respawn after the decision (the car back on the first lap) ends the fast settings for good.
    "bp_gc_windows": (),
    "bp_gc_min_lat": 20.0,
    "bp_gc_min_samples": 10,
    "bp_gc_slide_deg": 12.8,
    "bp_gc_decide_s": 5800.0,
    "bp_gc_fast_local": (),
    # The slide a car shows depends on the line, so the threshold is per line: ((fingerprint, threshold_deg), ...)
    # where fingerprint = line_fingerprint(x, y) of the exact line. When this is set and no entry matches, the
    # car never takes the fast settings (a threshold calibrated on one line must not be used on another).
    "bp_gc_lines": (),
    # A second speed plan for the fast settings: one speed per line point (submission.py fills it from the
    # "v_fast" array of raceline.npz). Once the grip check has chosen the fast settings, the target speeds and the
    # braking envelopes follow this plan instead of the line's own speeds. Empty = keep the line's speeds.
    "bp_gc_fast_v": (),
    # Statistic of each window: "median" (of samples turning at bp_gc_min_lat or more) or "p95" (95th percentile
    # of all samples at bp_gc_min_speed or more; steadier on the L19-family line).
    "bp_gc_stat": "median",
    "bp_gc_min_speed": 20.0,
    # Hand brake on straights (bp_hb 1; owner's ruling 6 Dec 2026). Where the line is straight (sideways
    # acceleration under bp_hb_lat) from here to bp_hb_look_s of travel ahead, and the car is at bp_hb_min_speed or
    # more, braking is done with the hand brake, the brake pedal at bp_hb_brake and the throttle closed: it builds
    # at once and reaches bp_hb_decel (real probe: 22.3 m/s2 at 70 m/s). There the envelope uses that braking
    # (times bp_usage), may lie above the plan, and the brake starts bp_hb_lead_on_s ahead. The hand brake is only
    # held while the car itself turns at under bp_hb_lat and the law asks for at least bp_hb_min_decel.
    "bp_hb": 0,
    "bp_hb_lat": 3.0,
    "bp_hb_look_s": 0.4,
    "bp_hb_min_speed": 30.0,
    "bp_hb_brake": 0.6,
    "bp_hb_v": (35.0, 50.0, 70.0),
    "bp_hb_decel": (16.5, 19.5, 22.3),
    "bp_hb_lead_on_s": 0.10,
    "bp_hb_min_decel": 15.0,
    # The plan's own hand-brake flags, one per line point (submission.py fills this from the "hand" array of
    # raceline.npz when the file has one). When present they replace the straightness rule above: a point
    # is a hand-brake point where its flag is 1 (bp_hb need not be set). The car then still vetoes the hand
    # brake while its own sideways acceleration is bp_hb_veto_lat or more or its slide is bp_hb_veto_slide_deg or more.
    "bp_hb_flags": (),
    "bp_hb_veto_lat": 4.0,
    "bp_hb_veto_slide_deg": 3.0,
    "bp_plan_min_drop": 2.0,        # m/s
    "bp_plan_margin": 5.0,          # the zone starts where the envelope is this far above the plan (m/s)
    "bp_usage": 0.92,               # share of the allowed braking the envelope uses (the rest is for corrections)
    "bp_lead_on_s": 0.20,           # pedals are sent this long before the envelope needs more deceleration ...
    "bp_lead_off_s": 0.20,          # ... and this long before it needs less
    "bp_response_s": 0.15,          # after one step of dead time the car's deceleration follows the pedals with this time constant
    "bp_release_decel": 1.5,        # deceleration (m/s^2) the pedals may still be giving at the point itself ...
    "bp_release_s": 0.30,           # ... and it may be e times more for each this much time before the point
    "bp_kp": 2.0,                   # extra deceleration per m/s above the envelope
    "bp_ki": 2.0,                   # ... and per m/s held for a second (within bp_integral_max, m/s^2)
    "bp_integral_max": 3.0,
    "bp_dt_s": 0.05,                # control step
    # A sliding car is slowed by the corner itself. With bp_scrub_feedback above 0, that share of the scrub the
    # car is suffering now (from its speed and yaw rate), beyond what the envelope counted on, is taken off
    # the deceleration asked from the pedals: the brake eases sooner into the corner and the throttle
    # opens fully through it while the car is at or under the envelope. 0 = off.
    "bp_scrub_feedback": 0.0,
    "bp_scrub_error_max": 0.0,      # with bp_scrub_under_only: "at or under" means a predicted speed error up to this (m/s)
    # Inside the same windows: no brake at all once the car turns at this many m/s^2 or more (0 = off). By then
    # the slide slows the car more than the plan asks; a brake still on only drags it under the plan.
    "bp_no_brake_turning": 0.0,
    "bp_scrub_under_only": 0,       # 1: while braking, only when the car is at or under the envelope (never eases the brake of a car that is too fast)
    # Inside the same windows: once the car is this far (m/s) under the envelope where it is now, while
    # turning at bp_under_turning (m/s^2) or more, the throttle is simply opened fully: in a corner at the
    # limit the slide does the slowing and any less throttle only loses speed. 0 = off.
    "bp_under_full_throttle": 0.0,
    "bp_under_turning": 12.0,
    "bp_window_lead_on_s": 0.0,     # inside the windows, these replace bp_lead_on_s and bp_lead_off_s (0 = keep those)
    "bp_window_lead_off_s": 0.0,
    "bp_scrub_windows": (),         # ((from, to), ...) distances along the line where the scrub feedback acts; empty = everywhere
    "bp_scrub_share": 0.7,          # share of the predicted cornering scrub (sideways accel x tan(slide)) counted in the envelope
    "bp_throttle_cap": 0.8,         # the throttle held against a full brake is at most this
    "bp_max_zone_m": 500.0,
    "bp_zone_before_m": 40.0,       # the zone starts this far before the plan's own braking point
    # Braking while turning. With the steering held, braking multiplies the car's slide angle by about
    # 1 / (1 - deceleration / bp_crit_decel(speed)) (model car: 8 times at 65 m/s with full brake and closed
    # throttle, 1.3 times at 30 m/s). The envelope allows only the deceleration that keeps the predicted
    # slide angle (slide of the corner alone, times that factor) under bp_slip_limit_deg.
    # Both limits apply: braking and turning together stay inside a circle of bp_circle_accel (m/s^2), and
    # the slide limit above. The model car, driven in closed loop, decides which values hold (see the
    # pedals report); 1e9 switches a limit off.
    "bp_circle_accel": 24.0,
    "bp_slip_limit_deg": 12.0,
    "bp_crit_v": (30.0, 40.0, 52.0, 65.0),
    "bp_crit_decel": (55.0, 26.0, 22.0, 19.0),
    "bp_slip_per_accel": 0.006,     # slide angle (rad) of a steady corner per m/s^2 of sideways acceleration ...
    "bp_slip_cubic": 8.0e-6,        # ... plus this times its cube
    "bp_curvature_smooth_m": 4.0,
    # The steering turns in before the line does (it aims at a point ahead) and the brake needs 0.3 s to
    # come off: the envelope takes the sharpest curvature of the line over this much travel ahead.
    "bp_turn_lead_s": 0.35,
    # While braking, the deceleration asked from the pedals is also limited by what is stable at the
    # sideways acceleration the car is making now (speed x yaw rate), times this. 0 = no such limit.
    "bp_measured_limit": 0.0,
    # Deceleration (m/s^2) of the car with the pedals held, straight, by speed (rows) and throttle (columns),
    # with the brake at 0 and at 1; in between it is close to linear in the brake. From the four-wheel model
    # of the car, which reproduces the step tests of run 94. (Brake 1, throttle 0 at 50 and 60 m/s read 16.96
    # and 18.10 there, below the values with a little throttle: the wheels chatter near locking. Raised to
    # 17.76 and 18.33 so that the map falls steadily as the throttle opens.)
    "bp_map_v": (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0),
    "bp_map_throttle": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "bp_map_brake0": ((3.42, 2.08, 0.65, -0.86, -2.46, -4.13), (6.58, 4.80, 2.88, 0.81, -1.40, -3.77), (9.46, 7.36, 5.03, 2.46, -0.35, -3.38), (12.04, 9.73, 7.07, 4.07, 0.71, -2.99), (14.23, 11.87, 9.01, 5.64, 1.77, -2.57), (15.54, 13.40, 10.65, 7.14, 2.84, -2.13), (16.93, 14.69, 11.87, 8.29, 3.83, -0.92)),
    "bp_map_brake1": ((10.65, 9.27, 7.78, 6.19, 4.51, 2.73), (13.52, 11.76, 9.86, 7.77, 5.52, 3.08), (16.46, 14.04, 11.83, 9.32, 6.52, 3.45), (17.01, 16.01, 13.64, 10.81, 7.53, 3.84), (17.76, 17.46, 15.17, 12.19, 8.53, 4.24), (18.33, 18.03, 15.78, 13.04, 9.39, 4.66), (19.25, 18.57, 16.46, 13.57, 9.83, 5.00)),
}


def wrap_angle(a):
    # type: (float) -> float
    return (a + math.pi) % (2 * math.pi) - math.pi


def nearest_index(line_xy, pos_xy, hint, window, lost_distance):
    # type: (np.ndarray, np.ndarray, int, int, float) -> int
    """Index of the line point nearest to pos_xy.

    Searches `window` points ahead of `hint` (wrapping round the loop). If the
    best of those is further than `lost_distance`, searches the whole line.
    """
    n = len(line_xy)
    idx = (int(hint) + np.arange(min(int(window), n) + 1)) % n
    d = np.linalg.norm(line_xy[idx] - pos_xy, axis=1)
    best = int(np.argmin(d))
    if d[best] <= lost_distance:
        return int(idx[best])
    return int(np.argmin(np.linalg.norm(line_xy - pos_xy, axis=1)))


def index_ahead(s, idx, distance):
    # type: (np.ndarray, int, float) -> int
    """First index at least `distance` metres ahead of idx along arc length s, wrapping."""
    n = len(s)
    total = float(s[-1] + (s[1] - s[0]))
    target = (float(s[idx]) + max(float(distance), 0.0)) % total
    return int(np.searchsorted(s, target - 1e-9)) % n


def heading_error(pos_xy, yaw, target_xy):
    # type: (np.ndarray, float, np.ndarray) -> float
    """Angle from the car's heading to the target point, in (-pi, pi]."""
    return wrap_angle(math.atan2(float(target_xy[1] - pos_xy[1]), float(target_xy[0] - pos_xy[0])) - float(yaw))


def curvature_limited_lookahead(lookahead, max_curvature, cut_m, min_m):
    """Shorten the look-ahead where the line ahead curves tightly (see lookahead_cut_m)."""
    if cut_m <= 0.0 or max_curvature <= 1e-9:
        return lookahead
    return max(min_m, min(lookahead, math.sqrt(8.0 * cut_m / max_curvature)))


def _line_curvature(line_xy, i, n):
    pa, pb, pc = line_xy[(i - 6) % n], line_xy[i], line_xy[(i + 6) % n]
    ab, bc, ac = pb - pa, pc - pb, pc - pa
    denom = float(np.hypot(*ab) * np.hypot(*bc) * np.hypot(*ac))
    return 2.0 * float(ab[0] * bc[1] - ab[1] * bc[0]) / denom if denom > 1e-6 else 0.0


def steer_command(pos_xy, yaw, target_xy, lookahead, params):
    # type: (np.ndarray, float, np.ndarray, float, Dict[str, float]) -> float
    """Pure pursuit: steer along the arc through the target point.

    When the target is behind the car (after a spin) the pure-pursuit angle
    shrinks towards zero, so full lock towards the target is used instead.
    """
    alpha = heading_error(pos_xy, yaw, target_xy)
    if abs(alpha) > math.pi / 2:
        return -1.0 if alpha > 0 else 1.0
    wheel = math.atan2(2.0 * params["wheelbase_m"] * math.sin(alpha), max(float(lookahead), 1e-3))
    return float(min(1.0, max(-1.0, -wheel / params["max_steer_rad"]))) + 0.0


def speed_command(speed, target, params, planned_accel=0.0, drag=0.0, throttle_floor=0.0):
    # type: (float, float, Dict[str, float], float, float, float) -> Tuple[float, float]
    """(throttle, brake), each in [0, 1], never both above zero.

    `planned_accel` is the acceleration the speed profile itself calls for here
    (negative in braking zones). Adding it means the car brakes when the plan
    brakes, instead of waiting until it is already several m/s too fast.
    `drag` is deceleration the car is suffering that the pedals must overcome
    (cornering scrub): the pedals are set for the wanted acceleration plus it.

    Smooth by construction: at the target speed it holds the throttle that keeps
    the speed steady, and eases off or on in proportion to the error. It never
    snaps the throttle shut at speed, which on this car is as abrupt as braking.
    """
    speed = max(float(speed), 0.0)
    accel_max = max(params["accel0"] - params["accel_slope"] * speed, 0.2)
    hold = min(0.95, params["hold_throttle0"] + params["hold_throttle_slope"] * speed)
    coast = params["coast_decel0"] + params["coast_decel_slope"] * speed
    wanted = float(planned_accel) + params["speed_kp"] * (float(target) - speed)
    wanted = min(accel_max, max(-params["max_decel"], wanted) + max(float(drag), 0.0))
    if wanted >= 0.0:
        return float(min(1.0, hold + (1.0 - hold) * wanted / accel_max)), 0.0
    floor = min(max(float(throttle_floor), 0.0), hold)
    throttle = max(0.0, hold * (1.0 + wanted / coast)) if -wanted <= coast else 0.0
    if throttle >= floor:
        brake = 0.0 if -wanted <= coast else min(1.0, (-wanted - coast) / params["brake_gain"])
        return float(throttle), float(brake)
    # Hold the floor; the engine then brakes less than wanted, and the brake pedal makes up the rest.
    engine_decel = coast * (1.0 - floor / hold)
    return float(floor), float(min(1.0, max(0.0, (-wanted - engine_decel) / params["brake_gain_floor"])))


def line_is_open(line_x, line_y):
    # type: (np.ndarray, np.ndarray) -> bool
    """True for a path that does not close on itself (the race-format line runs from the spawn
    point to beyond the finish): its last point is far from its first compared with the spacing."""
    n = len(line_x)
    if n < 3:
        return True
    spacing = math.hypot(float(line_x[1] - line_x[0]), float(line_y[1] - line_y[0]))
    gap = math.hypot(float(line_x[-1] - line_x[0]), float(line_y[-1] - line_y[0]))
    return gap > 5.0 * max(spacing, 1e-6)


def _lookup(value, xs, ys):
    return float(np.interp(float(value), xs, ys))


def pedal_decel(speed, throttle, brake, params):
    # type: (float, float, float, Dict[str, object]) -> float
    """Deceleration (m/s^2, negative = speeding up) the car settles to on a straight with the pedals held."""
    vs, ths = params["bp_map_v"], params["bp_map_throttle"]
    v = min(max(float(speed), vs[0]), vs[-1])
    rows = len(vs)
    i = 1
    while i < rows - 1 and v > vs[i]:
        i += 1
    f = (v - vs[i - 1]) / (vs[i] - vs[i - 1])
    out = []
    for table in (params["bp_map_brake0"], params["bp_map_brake1"]):
        lo = _lookup(throttle, ths, table[i - 1])
        hi = _lookup(throttle, ths, table[i])
        out.append(lo + f * (hi - lo))
    b = min(1.0, max(0.0, float(brake)))
    return out[0] + b * (out[1] - out[0])


def pedals_for_decel(speed, wanted, params):
    # type: (float, float, Dict[str, object]) -> Tuple[float, float]
    """(throttle, brake) that give the wanted deceleration (m/s^2; negative = acceleration) on a straight.

    Slowing is done with the brake fully on and the throttle held against it (up to bp_throttle_cap): at
    equal deceleration that loads the rear axle less than a closed throttle, whose engine braking goes
    55% to the rear. Below what that reaches, the brake comes off; below that, the throttle opens."""
    wanted = float(wanted)
    ths = params["bp_map_throttle"]
    cap = float(params["bp_throttle_cap"])

    def solve(brake, lo, hi):
        # throttle in [lo, hi] giving `wanted` at this brake setting; the map falls as the throttle opens
        d_lo, d_hi = pedal_decel(speed, lo, brake, params), pedal_decel(speed, hi, brake, params)
        if wanted >= d_lo:
            return lo
        if wanted <= d_hi:
            return hi
        knots = [lo] + [th for th in ths if lo < th < hi] + [hi]
        prev_t, prev_d = knots[0], d_lo
        for th in knots[1:]:
            d = pedal_decel(speed, th, brake, params)
            if d <= wanted <= prev_d and prev_d > d:
                return prev_t + (th - prev_t) * (prev_d - wanted) / (prev_d - d)
            if d < prev_d:
                prev_t, prev_d = th, d
        return hi

    if wanted >= pedal_decel(speed, cap, 1.0, params):
        return float(solve(1.0, 0.0, cap)), 1.0
    low = pedal_decel(speed, cap, 0.0, params)
    if wanted > low:
        return cap, float((wanted - low) / max(pedal_decel(speed, cap, 1.0, params) - low, 1e-6))
    return float(solve(0.0, cap, 1.0)), 0.0


def stable_decel(speed, sideways_accel, params):
    # type: (float, float, Dict[str, object]) -> float
    """Largest deceleration (m/s^2) allowed from the pedals while the car turns with this sideways
    acceleration: inside the circle of bp_circle_accel, and with the predicted slide angle under
    bp_slip_limit_deg (see DEFAULT_PARAMS)."""
    a = abs(float(sideways_accel))
    slide = params["bp_slip_per_accel"] * a + params["bp_slip_cubic"] * a ** 3
    limit = math.radians(float(params["bp_slip_limit_deg"]))
    if limit <= 0.0:
        return 0.0
    circle = float(params["bp_circle_accel"])
    inside = math.sqrt(max(0.0, circle * circle - a * a)) if circle < 1.0e6 else 1.0e9
    return max(0.0, min(inside, _lookup(speed, params["bp_crit_v"], params["bp_crit_decel"]) * (1.0 - slide / limit)))


def brake_envelopes(line_v, line_s, curvature, params):
    # type: (np.ndarray, np.ndarray, np.ndarray, Dict[str, object]) -> list
    """For each entry of brake_points: dict(start, end, speed, v) where start..end are line indices (end may
    be smaller than start when the zone crosses the start of the lap), speed is the speed wanted at the
    point, and v[k] is the highest speed at index (start + k) from which the car still reaches the point at
    that speed. The zone starts where the plan's own speed stops rising before the point."""
    n = len(line_s)
    total = float(line_s[-1] + (line_s[1] - line_s[0]))
    zones = []
    shared = params
    for entry in shared["brake_points"]:
        point_s, point_v = entry[0], entry[1]
        params = shared
        if len(entry) > 2:
            params = dict(shared)
            params["bp_slip_limit_deg"] = float(entry[2])     # this zone's own slide limit
        end = int(np.searchsorted(line_s, float(point_s) % total)) % n
        v = float(point_v)
        speeds = [v]
        pedal = [0.0]
        scrubs = [0.0]
        i = end
        length = 0.0
        onset = None
        before = 0.0                                # seconds of travel left to the point
        while length < params["bp_max_zone_m"]:
            j = (i - 1) % n
            ds = (float(line_s[i]) - float(line_s[j])) % total
            # stop where the plan's own braking began: before that the speed controller is in charge
            if line_v[j] < line_v[i] - 1e-9 and length >= 20.0 and onset is None:
                onset = length
            if v > 90.0 or (onset is not None and length >= onset + params["bp_zone_before_m"]):
                break
            reach = max(1, int(round(v * params["bp_turn_lead_s"] / max(ds, 1e-6))))
            sharpest = max(abs(float(curvature[(j + m) % n])) for m in range(reach + 1))
            decel_turn = stable_decel(v, v * v * sharpest, params)
            sideways = v * v * abs(float(curvature[j]))
            decel = params["bp_usage"] * min(pedal_decel(v, 0.0, 1.0, params), decel_turn)
            # the brake cannot come off at once: towards the point the envelope lets the deceleration die
            # away the way the car's does after release
            decel = min(decel, params["bp_release_decel"] * math.exp(min(before / max(params["bp_release_s"], 1e-3), 20.0)))
            before += ds / max(v, 1.0)
            pedal.append(decel)
            # a sliding car is slowed by the corner itself; that part needs no pedal
            slide = params["bp_slip_per_accel"] * sideways + params["bp_slip_cubic"] * sideways ** 3
            scrubs.append(params["bp_scrub_share"] * sideways * math.tan(min(slide, 0.6)))
            decel += scrubs[-1]
            v = math.sqrt(v * v + 2.0 * max(decel, 0.0) * ds)
            speeds.append(v)
            i = j
            length += ds
        speeds.reverse()
        pedal.reverse()
        scrubs.reverse()
        zones.append({"start": i, "end": end, "speed": float(point_v), "v": np.array(speeds), "pedal": np.array(pedal), "scrub": np.array(scrubs),
                      "count": len(speeds)})
    return zones


def plan_envelopes(line_v, line_s, curvature, params, is_open=False):
    # type: (np.ndarray, np.ndarray, np.ndarray, Dict[str, object], bool) -> list
    """Zones as brake_envelopes returns them, one for every stretch where the plan slows (see bp_follow_plan)."""
    n = len(line_s)
    total = float(line_s[-1] + (line_s[1] - line_s[0]))
    zones = []
    shared = params
    i = 0
    while i < n - 1:
        if line_v[i + 1] >= line_v[i] - 1e-6:
            i += 1
            continue
        first, low, j = i, i + 1, i + 1
        while j < n - 1 and j - low <= 8:           # the slowing may pause for a few points
            j += 1
            if line_v[j] < line_v[low] - 1e-6:
                low = j
        i = low + 1
        params = shared
        if line_v[first] - line_v[low] < params["bp_plan_min_drop"]:
            continue
        local = {}
        for stretch in shared["bp_zone_local"]:
            if float(stretch[0]) <= float(line_s[low]) <= float(stretch[1]):
                local = dict((str(a), b) for a, b in stretch[2])
                params = dict(shared)
                params.update(local)
                break
        v = float(line_v[low])
        speeds, pedal, scrubs, hands = [v], [0.0], [0.0], [0.0]
        k, length, before = low, 0.0, 0.0
        while length < params["bp_max_zone_m"] and (k > 0 or not is_open):
            j = (k - 1) % n
            ds = (float(line_s[k]) - float(line_s[j])) % total
            reach = max(1, int(round(v * params["bp_turn_lead_s"] / max(ds, 1e-6))))
            sharpest = max(abs(float(curvature[min(n - 1, j + m) if is_open else (j + m) % n])) for m in range(reach + 1))
            sideways = v * v * abs(float(curvature[j]))
            allowed = params["bp_usage"] * min(pedal_decel(v, 0.0, 1.0, params), stable_decel(v, v * v * sharpest, params))
            allowed = min(allowed, params["bp_release_decel"] * math.exp(min(before / max(params["bp_release_s"], 1e-3), 20.0)))
            before += ds / max(v, 1.0)
            slide = params["bp_slip_per_accel"] * sideways + params["bp_slip_cubic"] * sideways ** 3
            scrub = params["bp_scrub_share"] * sideways * math.tan(min(slide, 0.6))
            hand = False
            flags = params["bp_hb_flags"]
            if flags and len(flags) == n:
                hand = flags[j] > 0.5
            elif params["bp_hb"] and v >= params["bp_hb_min_speed"]:
                look = max(1, int(round(v * params["bp_hb_look_s"] / max(ds, 1e-6))))
                bend = max(abs(float(curvature[min(n - 1, j + m) if is_open else (j + m) % n])) for m in range(look + 1))
                hand = v * v * bend < params["bp_hb_lat"]
            if hand:
                allowed = max(allowed, params["bp_usage"] * _lookup(v, params["bp_hb_v"], params["bp_hb_decel"]))
                allowed = min(allowed, params["bp_release_decel"] * math.exp(min(before / max(params["bp_release_s"], 1e-3), 20.0)))
            latest = math.sqrt(v * v + 2.0 * max(allowed + scrub, 0.0) * ds)
            inside = first <= j < low
            if inside and line_v[j] < latest and not hand and not ((params["bp_hb"] or params["bp_hb_flags"]) and line_v[j] < v):
                # the plan asks for less than the car may do here: follow the plan
                new = float(line_v[j])
                pedal.append(max(0.0, (new * new - v * v) / (2.0 * max(ds, 1e-6)) - scrub))
            else:
                new = latest
                pedal.append(allowed)
            v = new
            speeds.append(v)
            scrubs.append(scrub)
            hands.append(1.0 if hand else 0.0)
            k = j
            length += ds
            if not inside and (v > line_v[j] + params["bp_plan_margin"] or v > 90.0):
                # with the hand brake the envelope may start above the plan: keep the zone going back far enough
                # that the plan-following speed controller never brakes for this stop on its own
                if not ((params["bp_hb"] or params["bp_hb_flags"]) and (float(line_s[first]) - float(line_s[j])) % total < params["bp_zone_before_m"]):
                    break
        speeds.reverse()
        pedal.reverse()
        scrubs.reverse()
        hands.reverse()
        zones.append({"hand": np.array(hands), "start": k, "end": low, "speed": float(line_v[low]), "v": np.array(speeds), "pedal": np.array(pedal), "scrub": np.array(scrubs),
                      "count": len(speeds), "local": local})
    return zones


def brake_to_point(line_xy, line_v, line_s, idx, speed, params, state, yaw=None):
    # type: (np.ndarray, np.ndarray, np.ndarray, int, float, Dict[str, object], Dict[str, object], Optional[float]) -> Optional[Tuple[float, float]]
    """(throttle, brake) while the car is inside a braking zone of brake_points, else None.

    Until the car's speed meets the envelope (read bp_lead_on_s of travel ahead) the throttle stays open.
    From then on the pedals are those the envelope needs a lead time ahead, corrected for the speed error
    now. Beyond the point the envelope needs no pedal, so the release also comes a lead time early and the
    deceleration has died away at the point."""
    n = len(line_s)
    key = (n, float(line_s[-1]), float(line_v[n // 3]), float(np.sum(line_v)), tuple(tuple(p) for p in params["brake_points"]), params["bp_usage"],
           params["bp_slip_limit_deg"], params["bp_scrub_share"], params["bp_turn_lead_s"], params["bp_circle_accel"], params["bp_release_decel"], params["bp_release_s"],
           params["bp_follow_plan"], params["bp_plan_min_drop"], params["bp_plan_margin"], params["bp_hb"], params["bp_hb_lat"], params["bp_hb_look_s"],
           params["bp_hb_min_speed"], tuple(params["bp_hb_v"]), tuple(params["bp_hb_decel"]), len(params["bp_hb_flags"]),
           float(sum(params["bp_hb_flags"])),
           tuple((float(a), float(b), tuple(tuple(x) for x in c)) for a, b, c in params["bp_zone_local"]))       # (bp_scrub_feedback acts at run time only)
    cached = state.get("bp")
    if cached is None or cached[0] != key:
        _, curvature = line_geometry(line_xy[:, 0], line_xy[:, 1], params["bp_curvature_smooth_m"])
        zones = brake_envelopes(line_v, line_s, curvature, params)
        if params["bp_follow_plan"]:
            zones = zones + plan_envelopes(line_v, line_s, curvature, params, line_is_open(line_xy[:, 0], line_xy[:, 1]))
        cached = (key, zones)
        state["bp"] = cached
    turning = None                              # sideways acceleration the car is making, from the change of yaw
    seen = state.get("bp_yaw")
    if yaw is not None:
        state["bp_yaw"] = (float(yaw), int(idx))
        if seen is not None and (idx - seen[1]) % n < 20:
            turning = abs(speed * wrap_angle(float(yaw) - seen[0]) / float(params["bp_dt_s"]))
    accel = 0.0                                 # measured acceleration, from the change of speed
    before = state.get("bp_speed")
    state["bp_speed"] = (float(speed), int(idx))
    if before is not None and (idx - before[1]) % n < 20 and abs(speed - before[0]) < 3.0:
        accel = (speed - before[0]) / float(params["bp_dt_s"])
    zone, number = None, -1
    for number, z in enumerate(cached[1]):
        offset = (idx - z["start"]) % n
        if offset < z["count"] - 1:
            zone = z
            break
    if zone is None:
        state.pop("bp_braking", None)
        return None
    if zone.get("local"):
        params = dict(params)
        params.update(zone["local"])
    total = float(line_s[-1] + (line_s[1] - line_s[0]))
    spacing = total / n
    last = zone["count"] - 1

    def read(name, position, beyond):
        if position >= last:
            return beyond
        k = int(position)
        return float(zone[name][k] + (position - k) * (zone[name][k + 1] - zone[name][k]))

    lead_on, lead_off = float(params["bp_lead_on_s"]), float(params["bp_lead_off_s"])
    if (params["bp_window_lead_on_s"] > 0.0 or params["bp_window_lead_off_s"] > 0.0) and params["bp_scrub_windows"]:
        here_s = float(line_s[idx])
        if any(float(w[0]) <= here_s <= float(w[1]) for w in params["bp_scrub_windows"]):
            lead_on = float(params["bp_window_lead_on_s"]) or lead_on
            lead_off = float(params["bp_window_lead_off_s"]) or lead_off
    hand_zone = bool(params["bp_hb"] or params["bp_hb_flags"]) and "hand" in zone and bool(zone["hand"].any())
    if hand_zone and offset <= float(np.nonzero(zone["hand"] > 0.5)[0][-1]):
        lead_on = min(lead_on, float(params["bp_hb_lead_on_s"]))     # up to the end of the hand-brake stretch
    on_at = offset + speed * lead_on / spacing
    off_at = offset + speed * lead_off / spacing
    braking = state.get("bp_braking")            # [zone number, accumulated correction, deceleration last asked for] once braking has begun
    if braking is not None and braking[0] != number:
        braking = None
    first_share, first_gap = 1.0, 0.0            # share of this step the braking applies (bp_substep)
    if braking is None and speed >= read("v", on_at, zone["speed"]):
        braking = [number, 0.0, -accel]
    elif braking is None and params["bp_substep"]:
        dt = float(params["bp_dt_s"])
        gap_now = speed - read("v", on_at, zone["speed"])
        speed_next = speed + accel * dt
        gap_next = speed_next - read("v", on_at + speed * dt / spacing + accel * dt * lead_on / spacing, zone["speed"])
        if gap_next >= 0.0 > gap_now:
            share = 1.0 - (-gap_now) / max(gap_next - gap_now, 1e-6)    # share of the step after the crossing
            braking = [number, 0.0, -accel]
            first_share = share
            first_gap = gap_now
    suffered = 0.0                               # cornering scrub now, from the turning the car is doing
    feedback = float(params["bp_scrub_feedback"])
    windows = params["bp_scrub_windows"]
    under = float(params["bp_under_full_throttle"])
    no_brake = float(params["bp_no_brake_turning"])
    if (feedback > 0.0 or under > 0.0 or no_brake > 0.0) and windows:
        here_s = float(line_s[idx])
        if not any(float(w[0]) <= here_s <= float(w[1]) for w in windows):
            feedback = 0.0
            under = 0.0
            no_brake = 0.0
    if under > 0.0 and turning is not None and turning >= params["bp_under_turning"] and speed <= read("v", offset, zone["speed"]) - under:
        if braking is not None:
            braking[1] = min(braking[1], 0.0)
            braking[2] = 0.0
            state["bp_braking"] = braking
        return 1.0, 0.0
    if feedback > 0.0 and turning is not None:
        slide_now = params["bp_slip_per_accel"] * turning + params["bp_slip_cubic"] * turning ** 3
        suffered = turning * math.tan(min(slide_now, 0.6))
    if braking is None:
        state.pop("bp_braking", None)
        wanted = float(params["bp_kp"]) * (speed - read("v", on_at, zone["speed"]))      # negative: speed up
        wanted -= feedback * suffered
    else:
        # Speed error a lead time ahead. The speed then is predicted from the acceleration the car has now,
        # moving towards what was last asked for with the pedals' lag. Compared with the error here and
        # now, this neither eases the brake while it is still building up nor opens the throttle while it
        # is still coming off.
        lead = lead_on
        lag = max(float(params["bp_response_s"]), 1e-3)
        settling = max(lead - float(params["bp_dt_s"]), 0.0)
        settling -= lag * (1.0 - math.exp(-settling / lag))
        error = speed + accel * lead + (-braking[2] - accel) * settling - read("v", on_at, zone["speed"])
        limit = float(params["bp_integral_max"])
        braking[1] = min(limit, max(-limit, braking[1] + float(params["bp_ki"]) * error * float(params["bp_dt_s"])))
        state["bp_braking"] = braking
        ahead = min(read("pedal", on_at, 0.0), read("pedal", off_at, 0.0))
        wanted = ahead + float(params["bp_kp"]) * error + braking[1]
        if first_share < 1.0:
            wanted = first_share * wanted + (1.0 - first_share) * float(params["bp_kp"]) * first_gap
        if error <= float(params["bp_scrub_error_max"]) or not params["bp_scrub_under_only"]:
            wanted -= feedback * max(0.0, suffered - read("scrub", on_at, 0.0))
        # the correction may use the reserve the envelope left (bp_usage), no more: braking harder than
        # that while turning is what spins the car, and arriving a little fast is the lesser evil
        allowed = max(read("pedal", offset, 0.0), ahead) / max(float(params["bp_usage"]), 0.1)
        if wanted > allowed:
            wanted = allowed
            braking[1] = min(braking[1], 0.0)
        if turning is not None and params["bp_measured_limit"] > 0.0:
            wanted = min(wanted, params["bp_measured_limit"] * stable_decel(speed, turning, params))
        braking[2] = wanted
    if (braking is not None and hand_zone and speed >= params["bp_hb_min_speed"] and wanted >= params["bp_hb_min_decel"]
            and zone["hand"][min(int(offset), last)] > 0.5 and zone["hand"][min(int(math.ceil(off_at)), last)] > 0.5
            and (turning is None or turning < (params["bp_hb_veto_lat"] if params["bp_hb_flags"] else params["bp_hb_lat"]))
            and abs(float(state.get("bp_slide", 0.0))) < math.radians(float(params["bp_hb_veto_slide_deg"]))):
        state["bp_hand"] = 1.0
        return 0.0, float(params["bp_hb_brake"])
    throttle, brake = pedals_for_decel(speed, wanted, params)
    if no_brake > 0.0 and brake > 0.0 and turning is not None and turning >= no_brake:
        brake = 0.0
        if braking is not None:
            braking[1] = min(braking[1], 0.0)        # do not store up a correction the brake is not allowed to make
            braking[2] = min(braking[2], pedal_decel(speed, throttle, 0.0, params))
    return throttle, brake


def line_geometry(line_x, line_y, smooth_m=4.0):
    # type: (np.ndarray, np.ndarray, float) -> Tuple[np.ndarray, np.ndarray]
    """Heading (radians, not unwrapped) and signed curvature (1/m, positive = left turn) at
    every point of a line. The curvature is averaged over about smooth_m metres. A closed line
    is treated as a loop; an open one (see line_is_open) is continued straight beyond both ends."""
    x = np.asarray(line_x, dtype=float)
    y = np.asarray(line_y, dtype=float)
    n = len(x)
    pad = 0
    if line_is_open(x, y) and n >= 3:
        pad = 12
        k = np.arange(pad, 0, -1.0)
        x = np.concatenate([x[0] - k * (x[1] - x[0]), x, x[-1] + k[::-1] * (x[-1] - x[-2])])
        y = np.concatenate([y[0] - k * (y[1] - y[0]), y, y[-1] + k[::-1] * (y[-1] - y[-2])])
    dx = np.roll(x, -1) - np.roll(x, 1)
    dy = np.roll(y, -1) - np.roll(y, 1)
    heading = np.arctan2(dy, dx)
    chord = np.maximum(np.hypot(dx, dy), 1e-9)
    turn = np.roll(heading, -1) - np.roll(heading, 1)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    curvature = turn / chord
    half = int(round(0.5 * smooth_m / max(float(np.median(chord)) * 0.5, 1e-6)))
    half = min(half, 8)
    if half >= 1 and len(x) > 4 * half + 2:
        kernel = np.ones(2 * half + 1) / (2 * half + 1.0)
        padded = np.concatenate([curvature[-half:], curvature, curvature[:half]])
        curvature = np.convolve(padded, kernel, mode="valid")
    if pad:
        heading, curvature = heading[pad:pad + n], curvature[pad:pad + n].copy()
        edge = min(half + 2, n // 2)                # these points saw the straight continuation: hold the last clean value
        curvature[:edge] = curvature[edge]
        curvature[n - edge:] = curvature[n - edge - 1]
    return heading, curvature


def _ahead(line_s, idx, distance, is_open):
    # type: (np.ndarray, int, float, bool) -> int
    """index_ahead for the model-based laws: on an open path it stops at the last point instead of
    wrapping round to the first (which is somewhere else entirely)."""
    if not is_open:
        return index_ahead(line_s, idx, distance)
    target = float(line_s[idx]) + max(float(distance), 0.0)
    return int(min(len(line_s) - 1, np.searchsorted(line_s, target - 1e-9)))


def steer_lock(speed, params):
    # type: (float, Dict[str, object]) -> float
    """Wheel angle (radians) that a steer command of 1.0 gives at this speed."""
    return float(params["steer_lock_rad"]) * float(np.interp(speed * 3.6, params["steer_lock_kmh"], params["steer_lock_factor"]))


def wheel_for_curvature(curvature, speed, params):
    # type: (float, float, Dict[str, object]) -> float
    """Commanded wheel angle (positive = left) that holds this curvature at this speed."""
    sideways = speed * speed * curvature
    return params["ff_length_m"] * curvature + params["ff_understeer"] * sideways + params["ff_understeer_cubic"] * sideways ** 3


def rate_limited(previous, wanted, params):
    # type: (float, float, Dict[str, object]) -> float
    """The steer command the car actually applies one step after `previous` when `wanted` is asked:
    it moves towards zero at mpc_rate_down per second and away from zero at mpc_rate_up."""
    room = float(params["steer_dt_s"])
    c = float(previous)
    wanted = float(wanted)
    if c != 0.0 and (wanted * c < 0.0 or abs(wanted) < abs(c)):
        goal = wanted if wanted * c > 0.0 else 0.0
        fall = min(abs(c - goal), params["mpc_rate_down"] * room)
        c -= math.copysign(fall, c)
        room -= fall / params["mpc_rate_down"]
    if abs(wanted) > abs(c) or wanted * c < 0.0:
        c += math.copysign(min(abs(wanted - c), params["mpc_rate_up"] * max(room, 0.0)), wanted - c)
    return c


def _predictive_correction(line_xy, line_s, heading, curvature, idx, along, pos_xy, yaw, speed, course, yaw_rate,
                           applied, lead_m, params, pending=(), is_open=False, accel=0.0):
    """Wheel-angle correction (radians, positive = left) that minimises the predicted distance from
    the line over the horizon, for a constant correction added to the feedforward steering.

    The car is simulated from its measured state (sideways speed from the velocity vector, yaw rate
    from the change of yaw, wheel angle from the commands already sent) with a two-axle model."""
    dt = float(params["steer_dt_s"])
    steps = max(2, int(round(params["mpc_horizon_s"] / dt)))
    first = min(steps - 1, int(round(params["mpc_first_s"] / dt)))
    wb = params["mpc_wheelbase"]
    a = params["mpc_front_share"] * wb
    b = wb - a
    mass, iz, cf, cr = params["mpc_mass"], params["mpc_yaw_inertia"], params["mpc_cf"], params["mpc_cr"]
    peak_f = params["mpc_peak_accel"] * mass * b / wb
    peak_r = params["mpc_peak_accel"] * mass * a / wb
    lag = max(float(params["mpc_wheel_lag_s"]), 1e-3)
    slip_now = wrap_angle(float(course) - float(yaw)) if course is not None else 0.0
    u = max(speed * math.cos(slip_now), 3.0)
    w = speed * math.sin(slip_now)
    r = float(yaw_rate)
    scale = params["mpc_steer_scale"]
    lock = steer_lock(speed, params)
    d = -float(applied) * lock * scale
    behind = float(params["mpc_origin_behind_m"])
    track = float(params["mpc_track_m"])
    cubic = bool(params["mpc_tyre_cubic"])
    psi = float(yaw)
    x, y = float(pos_xy[0]) + behind * math.cos(psi), float(pos_xy[1]) + behind * math.sin(psi)     # centre of mass
    if params["mpc_brake_grip"] > 0.0 and accel < 0.0:
        share = math.sqrt(max(0.25, 1.0 - min(1.0, -float(accel) / params["mpc_brake_grip"]) ** 2))
        peak_f *= share
        peak_r *= share
    accel = float(accel) * float(params["mpc_use_accel"])
    ws, rs, ds, ys, ps = 0.0, 0.0, 0.0, 0.0, 0.0          # response to one radian of extra commanded wheel angle
    n = len(line_xy)
    travelled = float(along)
    cmd = float(applied)
    num, den = 0.0, 0.0
    sub = 2
    h = dt / sub
    waiting = len(pending)
    for k in range(steps):
        if k < waiting:
            wanted = float(pending[k])              # already sent, not yet acting: the correction cannot change it
        else:
            j = _ahead(line_s, idx, travelled + lead_m, is_open)
            wanted = -wheel_for_curvature(float(curvature[j]), speed, params) / lock
        cmd = rate_limited(cmd, min(1.0, max(-1.0, wanted)), params)
        target = -cmd * lock * scale
        for _ in range(sub):
            d += (target - d) * min(1.0, h / lag)
            if k >= waiting:
                ds += (scale - ds) * min(1.0, h / lag)
            de = d
            if track > 0.0 and abs(d) > 1e-4:
                de = 0.5 * (d + math.copysign(math.atan(wb / (track + wb / math.tan(abs(d)))), d))   # mean of inner and outer wheel
            af = de - (w + a * r) / u
            ar = -(w - b * r) / u
            if peak_f > 0.0 and cubic:
                kf = min(3.0, abs(cf * af / peak_f))
                kr = min(3.0, abs(cr * ar / peak_r))
                ff = math.copysign(peak_f * (kf - kf * kf / 3.0 + kf ** 3 / 27.0), af)
                fr = math.copysign(peak_r * (kr - kr * kr / 3.0 + kr ** 3 / 27.0), ar)
                gf = cf * (1.0 - kf / 3.0) ** 2
                gr = cr * (1.0 - kr / 3.0) ** 2
            elif peak_f > 0.0:
                ff = peak_f * math.tanh(cf * af / peak_f)
                fr = peak_r * math.tanh(cr * ar / peak_r)
                gf = cf * (1.0 - (ff / peak_f) ** 2)       # local stiffness, for the response to the correction
                gr = cr * (1.0 - (fr / peak_r) ** 2)
            else:
                ff, fr, gf, gr = cf * af, cr * ar, cf, cr
            sf = gf * (ds - (ws + a * rs) / u)
            sr = -gr * (ws - b * rs) / u
            w += h * ((ff + fr) / mass - u * r)
            r += h * ((a * ff - b * fr) / iz)
            ws += h * ((sf + sr) / mass - u * rs)
            rs += h * ((a * sf - b * sr) / iz)
            psi += h * r
            ps += h * rs
            x += h * (u * math.cos(psi) - w * math.sin(psi))
            y += h * (u * math.sin(psi) + w * math.cos(psi))
            ys += h * (ws + u * ps)
            travelled += h * u
            if accel != 0.0:
                u = max(3.0, u + h * accel)
        if k >= first:
            j = _ahead(line_s, idx, travelled, is_open)
            # walk to the nearest point: the car may be ahead of or behind where its speed alone would put it
            tx, ty = math.cos(heading[j]), math.sin(heading[j])
            ox, oy = x - behind * math.cos(psi), y - behind * math.sin(psi)       # the reported point: this is what must stay on the line
            offset_along = (ox - line_xy[j][0]) * tx + (oy - line_xy[j][1]) * ty
            j = j + int(round(offset_along / max(float(line_s[1] - line_s[0]), 1e-3)))
            j = min(n - 1, max(0, j)) if is_open else j % n
            error = (oy - line_xy[j][1]) * math.cos(heading[j]) - (ox - line_xy[j][0]) * math.sin(heading[j])
            gain = ys - behind * ps
            num += gain * error
            den += gain * gain
    if den <= 1e-12:
        return 0.0
    correction = -num / (den * (1.0 + params["mpc_regular"]) + params["mpc_regular_abs"] + 1e-9)
    clip = float(params["mpc_correction_clip"])
    if clip > 0.0:
        correction = min(clip, max(-clip, correction))
    return correction


def steering_params(here, params, state):
    # type: (float, Dict[str, object], Dict[str, object]) -> Dict[str, object]
    """params with the mpc_global / mpc_local steering settings for this place (cached in state)."""
    which = -1
    for k, stretch in enumerate(params["mpc_local"]):
        if float(stretch[0]) <= here <= float(stretch[1]):
            which = k
            break
    cache = state.get("mpc_params")
    if cache is None or cache[0] is not params:
        cache = (params, {})
        state["mpc_params"] = cache
    out = cache[1].get(which)
    if out is None:
        out = dict(params)
        out.update(dict(params["mpc_global"]))
        if which >= 0:
            out.update(dict(params["mpc_local"][which][2]))
        cache[1][which] = out
    return out


def model_steer(line_xy, line_s, idx, pos_xy, yaw, speed, course, params, state):
    # type: (np.ndarray, np.ndarray, int, np.ndarray, float, float, Optional[float], Dict[str, object], Dict[str, object]) -> float
    """Steer command for steer_mode 1 and 2 (see DEFAULT_PARAMS). `state` is a dict kept by the
    caller between steps; it holds the line's geometry, the previous yaw and the previous command."""
    n = len(line_xy)
    geometry = state.get("geometry")
    if geometry is None or geometry[0] != n or geometry[1] != float(line_xy[0][0]) or geometry[2] != float(line_xy[n // 2][1]):
        heading, curvature = line_geometry(line_xy[:, 0], line_xy[:, 1], params["ff_smooth_m"])
        geometry = (n, float(line_xy[0][0]), float(line_xy[n // 2][1]), heading, curvature, line_is_open(line_xy[:, 0], line_xy[:, 1]))
        state["geometry"] = geometry
    heading, curvature, is_open = geometry[3], geometry[4], geometry[5]
    dt = float(params["steer_dt_s"])

    # Yaw rate from the change of yaw since the previous step (none after a jump, such as a respawn).
    yaw_rate = None
    previous_rate = None
    accel = 0.0
    previous = state.get("previous")
    if previous is not None and abs(previous[1] - pos_xy[0]) + abs(previous[2] - pos_xy[1]) < 2.0 + 2.0 * speed * dt:
        yaw_rate = wrap_angle(yaw - previous[0]) / dt
        if len(previous) > 3:
            accel = min(25.0, max(-25.0, (speed - previous[3]) / dt))
            if previous[4] is not None and params["mpc_yaw_rate_lead"] > 0.0:
                change = yaw_rate - previous[4]
                previous_rate = yaw_rate
                yaw_rate += params["mpc_yaw_rate_lead"] * 0.5 * change
    else:
        state["applied"] = 0.0
        state["pending"] = []
        state["steer_integral"] = 0.0
    state["previous"] = (float(yaw), float(pos_xy[0]), float(pos_xy[1]), float(speed),
                         previous_rate if previous_rate is not None else yaw_rate)
    applied = float(state.get("applied", 0.0))
    pending = list(state.get("pending", []))       # commands sent that the car has not started to act on (mpc_delay_steps)

    # Where the car is against the line: distance along from point idx, and sideways (positive = left).
    tx, ty = math.cos(heading[idx]), math.sin(heading[idx])
    rel_x, rel_y = float(pos_xy[0] - line_xy[idx][0]), float(pos_xy[1] - line_xy[idx][1])
    along = rel_x * tx + rel_y * ty
    here_curvature = float(curvature[idx])
    line_heading = float(heading[idx]) + here_curvature * along

    lead_s = min(params["ff_lead_max_s"], params["ff_lead_s"] + params["ff_lead_per_mps"] * speed)
    lead_m = speed * lead_s
    ff_curvature = float(curvature[_ahead(line_s, idx, along + lead_m, is_open)])
    share = params["ff_curvature_from_yaw_rate"]
    if share > 0.0 and yaw_rate is not None and speed > 5.0:
        ff_curvature = (1.0 - share) * ff_curvature + share * yaw_rate / speed

    if params["steer_mode"] >= 2 and yaw_rate is not None and speed > 5.0:
        wheel = wheel_for_curvature(ff_curvature, speed, params)
        if params["mpc_integral"] > 0.0:
            side = -rel_x * ty + rel_y * tx                  # positive = car left of the line
            held = float(state.get("steer_integral", 0.0))
            if speed >= params["mpc_integral_min_speed"]:
                held += (-params["mpc_integral"] * side - held / max(params["mpc_integral_leak_s"], dt)) * dt
                held = min(params["mpc_integral_max"], max(-params["mpc_integral_max"], held))
            else:
                held = 0.0
            state["steer_integral"] = held
            wheel += held
        wheel += _predictive_correction(line_xy, line_s, heading, curvature, idx, along, pos_xy, yaw, speed, course,
                                        yaw_rate, applied, lead_m, params, pending, is_open, accel)
    else:
        # The way the car is travelling, predicted from its heading and the slide the corner causes.
        cap = params["fb_slip_accel_cap"]
        sideways = min(cap, max(-cap, speed * speed * here_curvature))
        if params["fb_slip_from_yaw_rate"] > 0.0 and yaw_rate is not None:
            # the sideways acceleration the car is actually making, in place of the planned one
            actual = min(cap, max(-cap, speed * yaw_rate))
            sideways += params["fb_slip_from_yaw_rate"] * (actual - sideways)
        predicted_slip = -params["slip_gain"] * sideways - params["slip_gain_cubic"] * sideways ** 3
        extra_slip = 0.0
        if params["fb_slip_share"] > 0.0 and course is not None and speed > 5.0 and yaw_rate is not None:
            seen = params["fb_slip_share"] * (wrap_angle(float(course) - yaw) - predicted_slip)
            blend = min(1.0, dt / max(float(params["fb_slip_smooth_s"]), dt))
            extra_slip = float(state.get("extra_slip", 0.0)) + blend * (seen - float(state.get("extra_slip", 0.0)))
        state["extra_slip"] = extra_slip
        travel = yaw + predicted_slip + extra_slip
        turn = wrap_angle(travel - line_heading)
        # At low speed the shortest look-ahead applies; it is lengthened by sqrt(gain) so that the
        # correction there is no stronger than pure pursuit at fb_min_m (full lock for 2 m of error otherwise).
        shortest = params["fb_min_m"] * math.sqrt(max(1.0, params["fb_gain"]))
        reach = min(params["fb_max_m"], max(shortest, speed * params["fb_time_s"]))
        j = _ahead(line_s, idx, along + reach, is_open)
        # The line from here to the target, carried over to start at the car and point the way it travels.
        from_x = float(line_xy[j][0] - line_xy[idx][0]) - along * tx
        from_y = float(line_xy[j][1] - line_xy[idx][1]) - along * ty
        cos_t, sin_t = math.cos(turn), math.sin(turn)
        predicted_x = float(pos_xy[0]) + cos_t * from_x - sin_t * from_y
        predicted_y = float(pos_xy[1]) + sin_t * from_x + cos_t * from_y
        end_heading = float(heading[j]) + turn
        miss = (float(line_xy[j][1]) - predicted_y) * math.cos(end_heading) - (float(line_xy[j][0]) - predicted_x) * math.sin(end_heading)
        span = max(math.hypot(from_x, from_y), 1.0)
        correction = params["fb_gain"] * 2.0 * miss / (span * span)
        if params["fb_yaw_damp"] > 0.0 and yaw_rate is not None and speed > 5.0:
            correction -= params["fb_yaw_damp"] * (yaw_rate / speed - here_curvature)
        limit = params["fb_max_curvature"]
        correction = min(limit, max(-limit, correction))
        wheel = wheel_for_curvature(ff_curvature + correction, speed, params)
    steer = float(min(1.0, max(-1.0, -wheel / steer_lock(speed, params)))) + 0.0
    pending.append(steer)
    delay = max(0, int(params["mpc_delay_steps"]))
    while len(pending) > delay:
        applied = rate_limited(applied, pending.pop(0), params)
    state["applied"] = applied
    state["pending"] = pending
    return steer


def lines_match(center_xy, waypoints_xy, tolerance=0.1):
    # type: (np.ndarray, np.ndarray, float) -> bool
    """True when the given waypoints are the track the stored line was built for:
    same count, same order, every point finite and within `tolerance` metres of
    its counterpart. Strict on purpose: a false "no" only costs the slow
    fallback, a false "yes" drives a line that does not fit the track."""
    center_xy = np.asarray(center_xy, dtype=float)
    waypoints_xy = np.asarray(waypoints_xy, dtype=float)
    if center_xy.shape != waypoints_xy.shape or len(center_xy) == 0:
        return False
    if not (np.isfinite(center_xy).all() and np.isfinite(waypoints_xy).all()):
        return False
    return bool(np.linalg.norm(center_xy - waypoints_xy, axis=1).max() <= tolerance)


def line_fingerprint(line_x, line_y):
    # type: (np.ndarray, np.ndarray) -> str
    """First 16 hex digits of the MD5 of the line's x and y values (float64): identifies a line exactly."""
    data = np.ascontiguousarray(np.asarray(line_x, dtype=np.float64)).tobytes() + np.ascontiguousarray(np.asarray(line_y, dtype=np.float64)).tobytes()
    return hashlib.md5(data).hexdigest()[:16]


def grip_check(line_s, idx, yaw, speed, course, params, state, line_xy=None):
    # type: (np.ndarray, int, float, float, Optional[float], Dict[str, object], Dict[str, object], Optional[np.ndarray]) -> Dict[str, object]
    """The params to brake with from now on (see bp_gc_ in DEFAULT_PARAMS); records the first lap's slide."""
    n = len(line_s)
    here = float(line_s[idx])
    seen = state.get("gc_yaw")
    state["gc_yaw"] = (float(yaw), int(idx))
    decided = state.get("gc_fast")
    if decided is None:
        turning = None
        if seen is not None and (idx - seen[1]) % n < 20:
            turning = abs(speed * wrap_angle(float(yaw) - seen[0]) / float(params["bp_dt_s"]))
        p95 = params["bp_gc_stat"] == "p95"
        if turning is not None and course is not None and (turning >= float(params["bp_gc_min_lat"])
                                                           or (p95 and speed >= float(params["bp_gc_min_speed"]))):
            for k, w in enumerate(params["bp_gc_windows"]):
                if float(w[0]) <= here <= float(w[1]):
                    state.setdefault("gc_samples", {}).setdefault(k, []).append(abs(math.degrees(wrap_angle(float(course) - float(yaw)))))
        if float(params["bp_gc_decide_s"]) <= here <= float(params["bp_gc_decide_s"]) + 300.0:
            samples = state.get("gc_samples", {})
            pick = (lambda a: float(np.percentile(a, 95))) if params["bp_gc_stat"] == "p95" else (lambda a: float(np.median(a)))
            medians = [pick(samples[k]) for k in range(len(params["bp_gc_windows"]))
                       if len(samples.get(k, ())) >= int(params["bp_gc_min_samples"])]
            ok = len(medians) == len(params["bp_gc_windows"])
            state["gc_score"] = float(np.mean(medians)) if ok else float("nan")
            threshold = float(params["bp_gc_slide_deg"])
            if params["bp_gc_lines"]:
                threshold = -1.0
                mark = line_fingerprint(line_xy[:, 0], line_xy[:, 1]) if line_xy is not None else ""
                state["gc_line"] = mark
                for key, value in params["bp_gc_lines"]:
                    if str(key) == mark:
                        threshold = float(value)
            state["gc_threshold"] = threshold
            decided = bool(ok and state["gc_score"] < threshold)        # at or above the threshold: never fast
            state["gc_fast"] = decided
            state.pop("gc_samples", None)
    elif decided and here < float(params["bp_gc_decide_s"]) - 1000.0:
        decided = False                         # respawned: back to the reserve for the rest of the race
        state["gc_fast"] = False
    if not decided:
        return params
    fast = state.get("gc_params")
    if fast is None or fast[0] is not params:
        fast = (params, dict(params, bp_zone_local=params["bp_gc_fast_local"]))
        state["gc_params"] = fast
    return fast[1]


def compute_control(line_x, line_y, line_v, line_s, pos_xy, yaw, speed, hint, params, course=None, state=None):
    # type: (np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, Dict[str, float], Optional[float], Optional[Dict[str, object]]) -> Tuple[Dict[str, object], int]
    """One control step. Returns (control dict for apply_action, index on the line).

    `state` is a dict the caller keeps between steps; the model-based steering laws
    (steer_mode 1 and 2) store the line's geometry and the previous step in it.

    `course` is the direction the car is actually moving (atan2 of its velocity).
    When given and the car is fast enough for it to be reliable, steering is
    computed from it instead of from the heading, which compensates for sliding.
    """
    n = len(line_x)
    if state is not None and state.get("gc_fast") and len(params.get("bp_gc_fast_v", ())) == n:
        fast_v = state.get("gc_fast_v")
        if fast_v is None:
            fast_v = np.asarray(params["bp_gc_fast_v"], dtype=float)
            state["gc_fast_v"] = fast_v
        line_v = fast_v                          # the fast speed plan (see bp_gc_fast_v)
    line_xy = np.stack([line_x, line_y], axis=1)
    pos_xy = np.asarray(pos_xy, dtype=float)[:2]
    speed = max(float(speed), 0.0)
    idx = nearest_index(line_xy, pos_xy, hint, int(params["search_window"]), params["lost_distance_m"])

    lookahead = min(params["lookahead_max_m"], max(params["lookahead_min_m"], speed * params["lookahead_time_s"]))
    if params.get("lookahead_cut_m", 0.0) > 0.0 and n >= 16:
        tightest = max(abs(_line_curvature(line_xy, index_ahead(line_s, idx, f * lookahead), n)) for f in (0.0, 0.25, 0.5, 0.75, 1.0))
        lookahead = curvature_limited_lookahead(lookahead, tightest, params["lookahead_cut_m"], params["lookahead_min_m"])
    target_xy = line_xy[index_ahead(line_s, idx, lookahead)]
    distance = float(np.linalg.norm(target_xy - pos_xy))
    facing_away = abs(heading_error(pos_xy, yaw, target_xy)) > math.pi / 2
    steer_from = yaw
    if params["slip_gain"] != 0.0 and not facing_away and n >= 16:
        # Signed curvature of the line a little ahead (positive = left turn), from three points 6 m apart.
        mid = index_ahead(line_s, idx, 0.5 * lookahead)
        pa, pb, pc = line_xy[(mid - 6) % n], line_xy[mid], line_xy[(mid + 6) % n]
        ab, bc, ac = pb - pa, pc - pb, pc - pa
        denom = float(np.hypot(*ab) * np.hypot(*bc) * np.hypot(*ac))
        if denom > 1e-6:
            curvature = 2.0 * float(ab[0] * bc[1] - ab[1] * bc[0]) / denom
            sideways = speed * speed * curvature          # planned sideways acceleration, signed
            steer_from = yaw - params["slip_gain"] * sideways - params["slip_gain_cubic"] * sideways ** 3
    if course is not None and speed >= params["course_min_speed_mps"] and not facing_away:
        steer_from = float(course)
    steer = steer_command(pos_xy, steer_from, target_xy, distance, params)
    if not facing_away and params["crosstrack_gain"] > 0.0:
        # Sideways distance from the line (positive = left of it); steer back towards it.
        nxt = line_xy[(idx + 1) % n] - line_xy[idx - 1]
        norm = float(np.hypot(nxt[0], nxt[1]))
        if norm > 1e-6:
            offset = float((pos_xy[1] - line_xy[idx][1]) * nxt[0] - (pos_xy[0] - line_xy[idx][0]) * nxt[1]) / norm
            extra = math.atan2(params["crosstrack_gain"] * offset, speed + 1.0)
            extra = min(params["crosstrack_max_rad"], max(-params["crosstrack_max_rad"], extra))
            steer = float(min(1.0, max(-1.0, steer + extra / params["max_steer_rad"])))
    if params.get("steer_mode", 0) and not facing_away and n >= 16:
        steer_params = params
        if params.get("mpc_global") or params.get("mpc_local"):
            steer_params = steering_params(float(line_s[idx]), params, state if state is not None else {})
        steer = model_steer(line_xy, line_s, idx, pos_xy, yaw, speed, course, steer_params, state if state is not None else {})
    elif state is not None:
        state.pop("previous", None)       # the model-based law must not difference across steps it did not see

    # Target speed a little ahead of the car, and the acceleration the plan asks for beyond it.
    here = index_ahead(line_s, idx, speed * params["speed_preview_s"])
    ahead = index_ahead(line_s, here, max(speed * params["speed_lookahead_s"], 3.0))
    total = float(line_s[-1] + (line_s[1] - line_s[0]))
    gap = (float(line_s[ahead]) - float(line_s[here])) % total
    target_speed = float(line_v[here])
    planned_accel = (float(line_v[ahead]) ** 2 - target_speed ** 2) / (2.0 * gap) if gap > 0.5 else 0.0
    if speed > target_speed:
        # Already too fast: do not start accelerating for what lies beyond the apex yet,
        # and do not add throttle against cornering scrub, which is helping here.
        planned_accel = min(planned_accel, 0.0)
    if facing_away:
        target_speed = min(target_speed, params["recover_speed_mps"])
        planned_accel = 0.0
    drag = 0.0
    if params["scrub_gain"] > 0.0 and not facing_away and n >= 16:
        pa, pb, pc = line_xy[(idx - 6) % n], line_xy[idx], line_xy[(idx + 6) % n]
        ab, bc, ac = pb - pa, pc - pb, pc - pa
        denom = float(np.hypot(*ab) * np.hypot(*bc) * np.hypot(*ac))
        if denom > 1e-6:
            here_curvature = 2.0 * float(ab[0] * bc[1] - ab[1] * bc[0]) / denom
            # From the PLANNED speed, not the actual one: using the actual speed would ask for
            # more throttle the faster the car is going, which feeds an overspeed.
            drag = params["scrub_gain"] * (min(speed, target_speed) ** 2 * here_curvature) ** 2
    if speed > target_speed:
        drag = 0.0
    floor = 0.0
    if not facing_away and n >= 16 and params["floor_fraction"] > 0.0:
        pa, pb, pc = line_xy[(here - 6) % n], line_xy[here], line_xy[(here + 6) % n]
        ab, bc, ac = pb - pa, pc - pb, pc - pa
        denom = float(np.hypot(*ab) * np.hypot(*bc) * np.hypot(*ac))
        if denom > 1e-6:
            sideways_planned = abs(2.0 * float(ab[0] * bc[1] - ab[1] * bc[0]) / denom) * min(speed, max(target_speed, 1.0)) ** 2
            hold = min(0.95, params["hold_throttle0"] + params["hold_throttle_slope"] * speed)
            floor = params["floor_fraction"] * hold * min(1.0, sideways_planned / params["floor_full_at_accel"])
    throttle, brake = speed_command(speed, target_speed, params, planned_accel, drag, floor)
    if params.get("bp_gc_windows") and state is not None:
        params = grip_check(line_s, idx, yaw, speed, course, params, state, line_xy)
    hand_brake = 0.0
    if (params.get("brake_points") or params.get("bp_follow_plan")) and not facing_away and n >= 16:
        if state is not None:
            state["bp_hand"] = 0.0
            state["bp_slide"] = wrap_angle(float(course) - float(yaw)) if course is not None and speed > 5.0 else 0.0
        zone_pedals = brake_to_point(line_xy, line_v, line_s, idx, speed, params, state if state is not None else {}, yaw)
        if zone_pedals is not None:
            throttle, brake = zone_pedals
            hand_brake = float(state.get("bp_hand", 0.0)) if state is not None else 0.0

    control = {
        "throttle": float(throttle),
        "steer": float(steer),
        "brake": float(brake),
        "hand_brake": hand_brake,
        "reverse": 0,
        "target_gear": 0,
    }
    return control, idx


# Test variant: settings changed for this run only.
DEFAULT_PARAMS.update({'lookahead_time_s': 0.7, 'lookahead_max_m': 60.0, 'slip_gain_cubic': 8e-06, 'steer_mode': 2, 'launch_reverse_steps': 2, 'launch_retries': 3, 'launch_stalled_mps': 0.2})


# Pedals variant: settings changed for this run only.
DEFAULT_PARAMS.update({'bp_follow_plan': 1, 'bp_slip_limit_deg': 24.0, 'bp_turn_lead_s': 0.1, 'bp_usage': 1.0, 'bp_lead_on_s': 0.15, 'bp_lead_off_s': 0.25})


# Pedals variant: settings changed for this run only.
DEFAULT_PARAMS.update({'bp_follow_plan': 1, 'bp_slip_limit_deg': 24.0, 'bp_turn_lead_s': 0.1, 'bp_usage': 1.0, 'bp_lead_on_s': 0.15, 'bp_lead_off_s': 0.25, 'bp_under_full_throttle': 0.2, 'bp_scrub_feedback': 1.0, 'bp_scrub_under_only': 1, 'bp_scrub_error_max': 1.5})


# Braking reserve (30 Nov 2026). The plan brakes at the car's whole capability, and real braking builds
# more slowly than the plan assumes, so the car used to reach the big stops 2 to 4 m/s over its plan
# (differently on every pass). Starting the brake earlier and building the braking envelope on 92% of
# the available braking leaves the law something in hand to catch up a late start.
DEFAULT_PARAMS.update({'bp_lead_on_s': 0.25, 'bp_usage': 0.92})


# Braking reserve only where it is needed (5 Dec 2026). Entry 6 overshot its plan by 2 to 4 m/s at the big
# stops, but it only came near a wall at the first and second chicanes (and the stops before the Lesmos).
# At the stop before the Ascari (about 4,078 m) and the last corner (about 5,511 m), entry 6 kept 0.31 m or more at
# every friction tested, so there the reserve is dropped and entry 6's settings return.
DEFAULT_PARAMS.update({'bp_zone_local': (
    (4038.0, 4118.0, (('bp_usage', 1.0), ('bp_lead_on_s', 0.15))), (9636.0, 9716.0, (('bp_usage', 1.0), ('bp_lead_on_s', 0.15))),
    (15234.0, 15314.0, (('bp_usage', 1.0), ('bp_lead_on_s', 0.15))), (5471.0, 5551.0, (('bp_usage', 1.0), ('bp_lead_on_s', 0.15))),
    (11069.0, 11149.0, (('bp_usage', 1.0), ('bp_lead_on_s', 0.15))), (16667.0, 16747.0, (('bp_usage', 1.0), ('bp_lead_on_s', 0.15))))})


# Grip check (5 Dec 2026). The first lap is driven with the reserve. Its slide angle in the first chicane and the
# Lesmo approach (880-1,150 m and 1,300-1,560 m) tells normal grip (real runs at our grip: 12.2 to 12.6 degrees,
# mean of the two medians) from 3% less (13.3 to 14.4) and 5% less (15.1 to 16.0). At our grip, laps 2 and 3 then
# brake as entry 6 did (lead 0.15 s, envelope on all of the braking); otherwise the reserve stays.
_E6 = (('bp_usage', 1.0), ('bp_lead_on_s', 0.15))
DEFAULT_PARAMS.update({'bp_gc_windows': ((880.0, 1150.0), (1300.0, 1560.0)), 'bp_gc_slide_deg': 12.8, 'bp_gc_decide_s': 5800.0,
                       'bp_gc_fast_local': DEFAULT_PARAMS['bp_zone_local'] + ((5800.0, 17000.0, _E6),)})


# K1 (6 Dec 2026): candidate P3's braking (coopt, roarcompete2026 0cceb09: lead and envelope share per zone, on the
# L19 line) ported onto bp_zone_local (bit-identical in the rig), plus:
# - the sub-step brake onset at the first chicane only (zone ending about 1,051 m of each lap): real runs showed that
#   braking one control step later there gives +1.3-1.6 m/s at release and +10-17 deg of slide;
# - the steering fix (insight4): the predictive correction cannot explode when the model's tyres saturate.
_CH = (('bp_lead_on_s', 0.1), ('bp_usage', 0.96), ('bp_substep', 1))
DEFAULT_PARAMS.update({'bp_zone_local': (
    (900.0, 1150.0, _CH), (6497.85, 6747.85, _CH), (12095.7, 12345.7, _CH),
    (1400.0, 1560.0, (('bp_lead_on_s', 0.1), ('bp_usage', 0.88))), (6997.85, 7157.85, (('bp_lead_on_s', 0.1), ('bp_usage', 0.88))),
    (12595.7, 12755.7, (('bp_lead_on_s', 0.1), ('bp_usage', 0.88))),
    (1700.0, 1900.0, (('bp_lead_on_s', 0.2), ('bp_usage', 0.88))), (7297.85, 7497.85, (('bp_lead_on_s', 0.2), ('bp_usage', 0.88))),
    (12895.7, 13095.7, (('bp_lead_on_s', 0.2), ('bp_usage', 0.88))),
    (2700.0, 3050.0, (('bp_lead_on_s', 0.2), ('bp_usage', 0.96))), (8297.85, 8647.85, (('bp_lead_on_s', 0.2), ('bp_usage', 0.96))),
    (13895.7, 14245.7, (('bp_lead_on_s', 0.2), ('bp_usage', 0.96))),
    (3950.0, 4150.0, (('bp_lead_on_s', 0.15), ('bp_usage', 0.88))), (9547.85, 9747.85, (('bp_lead_on_s', 0.15), ('bp_usage', 0.88))),
    (15145.7, 15345.7, (('bp_lead_on_s', 0.15), ('bp_usage', 0.88))),
    (5400.0, 5620.0, (('bp_lead_on_s', 0.1), ('bp_usage', 0.96))), (10997.85, 11217.85, (('bp_lead_on_s', 0.1), ('bp_usage', 0.96))),
    (16595.7, 16815.7, (('bp_lead_on_s', 0.1), ('bp_usage', 0.96)))),
    'bp_gc_windows': (), 'mpc_regular_abs': 0.1, 'mpc_correction_clip': 0.35})


# V (Push 2, 6 Dec 2026): entry 9 (K5) plus a grip-gated fast speed plan. Lap 1 is exactly K5. At the lap-1 check
# (95th percentile of the slide in 1,350-1,560 m; real K5 with the 5 ms sleep reads 25.04 at our grip, 25.99 at 0.99,
# 27.53 at 0.98) a score under 25.5 switches laps 2-3 to the line file's v_fast (bound's full-grip plan, built for
# these zones only); otherwise the race stays exactly K5. Braking settings are K5's in both modes.
DEFAULT_PARAMS.update({'bp_gc_windows': ((1350.0, 1560.0),), 'bp_gc_stat': 'p95',
                       'bp_gc_lines': (('9fddaa361a0fc250', 25.5),),
                       'bp_gc_fast_local': DEFAULT_PARAMS['bp_zone_local']})


# VBE (Push 3, 8 Dec 2026): entry 10 with the grip decision taken right after its window (1,570 m instead of 5,800 m),
# so that lap 1 also drives the fast plan from the second right-hander on. The line file's v_fast now carries
# v_fast B in lap 1 too (zones from 1,612 m). Window, statistic and threshold are entry 10's, so the score is the same;
# a reduced-grip car (score at or above the threshold) is never switched and drives entry 10 command for command.
DEFAULT_PARAMS.update({'bp_gc_decide_s': 1570.0})
