"""
Competition instructions:
Please do not change anything else but fill out the to-do sections.
"""

import asyncio
import os
from typing import List, Tuple, Dict, Optional
import roar_py_interface
import numpy as np

import driver_core

LOG_COLUMNS = ["t_step", "x", "y", "yaw", "speed", "target_speed", "idx", "throttle", "brake", "steer",
               "gc_score", "gc_fast", "gc_step"]      # grip check (driver_core.grip_check): empty until it has decided

def normalize_rad(rad : float):
    return (rad + np.pi) % (2 * np.pi) - np.pi

def filter_waypoints(location : np.ndarray, current_idx: int, waypoints : List[roar_py_interface.RoarPyWaypoint]) -> int:
    def dist_to_waypoint(waypoint : roar_py_interface.RoarPyWaypoint):
        return np.linalg.norm(
            location[:2] - waypoint.location[:2]
        )
    for i in range(current_idx, len(waypoints) + current_idx):
        if dist_to_waypoint(waypoints[i%len(waypoints)]) < 3:
            return i % len(waypoints)
    return current_idx

class RoarCompetitionSolution:
    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle : roar_py_interface.RoarPyActor,
        camera_sensor : roar_py_interface.RoarPyCameraSensor = None,
        location_sensor : roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor : roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor : roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor : roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor : roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.camera_sensor = camera_sensor
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.occupancy_map_sensor = occupancy_map_sensor
        self.collision_sensor = collision_sensor

        # The precomputed racing line: positions, target speeds and arc length,
        # plus the centre line it was built from (to check it fits this track).
        # If it cannot be read, the driver uses the starter behaviour instead.
        self.params = dict(driver_core.DEFAULT_PARAMS)
        self.use_line = False
        self.line_loaded = False
        try:
            line = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "raceline.npz"))
            self.line_x = np.asarray(line["x"], dtype=float)
            self.line_y = np.asarray(line["y"], dtype=float)
            self.line_v = np.asarray(line["v"], dtype=float)
            self.line_s = np.asarray(line["s"], dtype=float)
            self.line_center = np.stack([line["center_x"], line["center_y"]], axis=1)
            if "v_fast" in line.files and len(line["v_fast"]) == len(self.line_s):
                # the speed plan used once the grip check has chosen the fast settings (bp_gc_fast_v)
                self.params["bp_gc_fast_v"] = tuple(float(v) for v in line["v_fast"])
            if "hand" in line.files and len(line["hand"]) == len(self.line_s):
                # where the plan brakes with the hand brake (see bp_hb_flags in driver_core.DEFAULT_PARAMS)
                self.params["bp_hb_flags"] = tuple(float(f) for f in line["hand"])
            self.line_loaded = True
        except Exception:
            pass
        self.line_index = 0
        self.start_index = 0
        self.start_xy = None
        self.current_waypoint_idx = 0
        self.step_count = 0
        self.line_failures = 0
        self.launch_steps_done = 0
        self.launch_over = False
        self.launch_retries_used = 0
        self.launch_last_reverse = None
        self.launch_last_position = None
        self.last_control = None
        self.steer_state = {}      # kept between steps for the model-based steering laws (driver_core.model_steer)
        self.log_path = os.environ.get("ROAR_LOG_PATH") or None

    async def initialize(self) -> None:
        vehicle_location = self.location_sensor.get_last_gym_observation()

        # Only drive the stored line if it was built for the track we were given.
        try:
            if self.line_loaded:
                given = np.array([waypoint.location[:2] for waypoint in self.maneuverable_waypoints], dtype=float)
                self.use_line = driver_core.lines_match(self.line_center, given)
                line_xy = np.stack([self.line_x, self.line_y], axis=1)
                self.line_index = int(np.argmin(np.linalg.norm(line_xy - np.asarray(vehicle_location, dtype=float)[:2], axis=1)))
                self.start_index = self.line_index
                self.start_xy = (float(vehicle_location[0]), float(vehicle_location[1]))
        except Exception:
            self.use_line = False

        self.current_waypoint_idx = 10
        self.current_waypoint_idx = filter_waypoints(
            vehicle_location,
            self.current_waypoint_idx,
            self.maneuverable_waypoints
        )

    async def step(
        self
    ) -> None:
        """
        This function is called every world step.
        Note: You should not call receive_observation() on any sensor here, instead use get_last_observation() to get the last received observation.
        You can do whatever you want here, including apply_action() to the vehicle.
        """
        vehicle_location = self.location_sensor.get_last_gym_observation()
        vehicle_rotation = self.rpy_sensor.get_last_gym_observation()
        vehicle_velocity = self.velocity_sensor.get_last_gym_observation()
        vehicle_velocity_norm = float(np.linalg.norm(vehicle_velocity))

        control = None
        if self.use_line:
            try:
                # Back at the start and slow, but the index is far along the path: the runner has put the
                # car back after a crash and now counts three laps from here. Restart the path.
                if (self.start_xy is not None and vehicle_velocity_norm < 10.0 and self.line_index > self.start_index + 100
                        and abs(float(vehicle_location[0]) - self.start_xy[0]) + abs(float(vehicle_location[1]) - self.start_xy[1]) < 10.0):
                    self.line_index = self.start_index
                control, self.line_index = driver_core.compute_control(
                    self.line_x, self.line_y, self.line_v, self.line_s,
                    np.asarray(vehicle_location, dtype=float)[:2],
                    float(vehicle_rotation[2]),
                    vehicle_velocity_norm,
                    self.line_index,
                    self.params,
                    course=float(np.arctan2(vehicle_velocity[1], vehicle_velocity[0])),
                    state=self.steer_state,
                )
                self.line_failures = 0
                self.last_control = control
            except Exception:
                # A single failed step repeats the previous controls: swerving from the racing
                # line to the organisers' centre line at speed is itself dangerous. Only a
                # run of failures gives up on the line and finishes on the starter behaviour.
                self.line_failures += 1
                if self.last_control is not None and self.line_failures <= 5:
                    control = dict(self.last_control)
                else:
                    self.use_line = False
                    control = None
                    self._resync_waypoint_index(vehicle_location)
        if control is None:
            control = self._fallback_control(vehicle_location, vehicle_rotation, vehicle_velocity_norm)

        # Race start: the automatic gearbox will not engage first gear for over a second after
        # the car is spawned. Asking for reverse on the very first step makes it engage at once
        # (measured: first motion after 0.2 s instead of 1.1 s, 100 m reached 0.6 s sooner).
        # The step does not always take, so it can be repeated while the car is still standing
        # (see launch_retries in driver_core.DEFAULT_PARAMS). The launch is over for good once
        # the car has moved, once the window has passed, or if the car is ever put back at the
        # start after a crash (its gearbox is then already engaged).
        if self._launch_reverse(vehicle_location, vehicle_velocity_norm):
            control = dict(control)
            control["reverse"] = 1
            control["throttle"] = 1.0
            control["brake"] = 0.0
        self.launch_steps_done += 1

        try:
            self._log(vehicle_location, vehicle_rotation, vehicle_velocity_norm, control)
        except Exception:
            self.log_path = None  # logging is a convenience; never let it stop the car
        self.step_count += 1
        await self.vehicle.apply_action(control)
        # insight4 probe: let the control reach the simulator before the runner's tick (late-command test)
        await asyncio.sleep(0.005)
        return control

    def _launch_reverse(self, vehicle_location, speed) -> bool:
        """True when this step should ask for reverse to make first gear engage."""
        try:
            step = self.launch_steps_done
            here = (float(vehicle_location[0]), float(vehicle_location[1]))
            last = self.launch_last_position
            self.launch_last_position = here
            if self.launch_over:
                return False
            if last is not None and abs(here[0] - last[0]) + abs(here[1] - last[1]) > 5.0:
                self.launch_over = True                     # moved by the simulator: a respawn
                return False
            if speed >= 1.0 or step >= int(self.params.get("launch_window_steps", 60)):
                self.launch_over = True
                return False
            if step < int(self.params.get("launch_reverse_steps", 0)):
                self.launch_last_reverse = step
                return True
            every = max(2, int(self.params.get("launch_retry_step", 8)))
            if (self.launch_retries_used < int(self.params.get("launch_retries", 0)) and step >= every
                    and speed < float(self.params.get("launch_stalled_mps", 0.5))
                    and (self.launch_last_reverse is None or step - self.launch_last_reverse >= every - 1)
                    and step % every == 0):
                self.launch_retries_used += 1
                self.launch_last_reverse = step
                return True
            return False
        except Exception:
            self.launch_over = True
            return False

    def _resync_waypoint_index(self, vehicle_location) -> None:
        """Point the fallback at the waypoint nearest the car. Needed when switching
        mid-run: the starter's own search only accepts waypoints within 3 m."""
        try:
            given = np.array([waypoint.location[:2] for waypoint in self.maneuverable_waypoints], dtype=float)
            distance = np.linalg.norm(given - np.asarray(vehicle_location, dtype=float)[:2], axis=1)
            self.current_waypoint_idx = int(np.argmin(distance))
        except Exception:
            pass

    def _fallback_control(self, vehicle_location, vehicle_rotation, vehicle_velocity_norm) -> Dict:
        """The organisers' starter behaviour: follow the given waypoints at 20 m/s.
        Used when the stored racing line does not match the track."""
        # Find the waypoint closest to the vehicle
        self.current_waypoint_idx = filter_waypoints(
            vehicle_location,
            self.current_waypoint_idx,
            self.maneuverable_waypoints
        )
         # We use the 3rd waypoint ahead of the current waypoint as the target waypoint
        waypoint_to_follow = self.maneuverable_waypoints[(self.current_waypoint_idx + 3) % len(self.maneuverable_waypoints)]

        # Calculate delta vector towards the target waypoint
        vector_to_waypoint = (waypoint_to_follow.location - vehicle_location)[:2]
        heading_to_waypoint = np.arctan2(vector_to_waypoint[1],vector_to_waypoint[0])

        # Calculate delta angle towards the target waypoint
        delta_heading = normalize_rad(heading_to_waypoint - vehicle_rotation[2])

        # Proportional controller to steer the vehicle towards the target waypoint
        steer_control = (
            -8.0 / np.sqrt(vehicle_velocity_norm) * delta_heading / np.pi
        ) if vehicle_velocity_norm > 1e-2 else -np.sign(delta_heading)
        steer_control = np.clip(steer_control, -1.0, 1.0)

        # Proportional controller to control the vehicle's speed towards 20 m/s
        throttle_control = 0.05 * (20 - vehicle_velocity_norm)

        return {
            "throttle": float(np.clip(throttle_control, 0.0, 1.0)),
            "steer": float(steer_control),
            "brake": float(np.clip(-throttle_control, 0.0, 1.0)),
            "hand_brake": 0.0,
            "reverse": 0,
            "target_gear": 0
        }

    def _log(self, vehicle_location, vehicle_rotation, speed, control) -> None:
        """Append one CSV row per step when ROAR_LOG_PATH is set. Does nothing otherwise."""
        if self.log_path is None:
            return
        target = float(self.line_v[self.line_index]) if self.use_line else 20.0
        idx = self.line_index if self.use_line else self.current_waypoint_idx
        row = [
            self.step_count, float(vehicle_location[0]), float(vehicle_location[1]), float(vehicle_rotation[2]),
            speed, target, idx, control["throttle"], control["brake"], control["steer"],
        ]
        state = self.steer_state
        if "gc_fast" in state and "gc_step" not in state:
            state["gc_step"] = self.step_count              # logging only: the step the grip check decided at
        decided = "gc_fast" in state
        row += [float(state.get("gc_score", float("nan"))) if decided else "", (1 if state["gc_fast"] else 0) if decided else "",
                state.get("gc_step", "")]
        new_file = self.step_count == 0
        with open(self.log_path, "w" if new_file else "a") as f:
            if new_file:
                f.write(",".join(LOG_COLUMNS) + "\n")
            f.write(",".join(repr(v) if isinstance(v, float) else str(v) for v in row) + "\n")
