"""Lift and gripper checks for the RoboTwin-Instr picking tasks. Distances are in meters."""


def named_object_lifted_and_held(task, actor, modelname, origin_z, lift_thresh=0.02):
    """The named target must have gripper contact under `modelname` and a height
    gain greater than `lift_thresh` (default 0.02 m) relative to its setup pose.
    """
    z = float(actor.get_pose().p[2])
    lifted = (z - origin_z) > lift_thresh
    held = len(task.get_gripper_actor_contact_position(modelname)) > 0
    return bool(lifted and held)


class AttributePickMonitor:
    """The lift threshold defaults to 0.05 m above each object's initial height.
    The target must currently exceed its threshold. A distractor lift past its
    threshold at any physics step permanently invalidates the pick.
    """

    VERSION = "target-only-lift-v2"
    LIFT_THRESH = 0.05

    def __init__(self, initial_z, lift_thresh=LIFT_THRESH):
        self.initial_z = dict(initial_z)
        self.lift_thresh = lift_thresh
        self.lift = dict(target=0.0, distractor=0.0)
        self.peak_lift = dict(self.lift)
        self.first_lifted = None
        self.distractor_lifted_ever = False
        self.first_distractor_lift_action = None

    def observe(self, target_z, distractor_z, action_count=0):
        for name, z in (("target", target_z), ("distractor", distractor_z)):
            self.lift[name] = float(z) - self.initial_z[name]
            self.peak_lift[name] = max(self.peak_lift[name], self.lift[name])
        lifted = self.lifted
        if self.first_lifted is None and lifted is not None:
            self.first_lifted = lifted
        if self.lift["distractor"] > self.lift_thresh:
            if not self.distractor_lifted_ever:
                self.first_distractor_lift_action = int(action_count)
            self.distractor_lifted_ever = True

    @property
    def lifted(self):
        names = [name for name, lift in self.lift.items() if lift > self.lift_thresh]
        return "both" if len(names) == 2 else (names[0] if names else None)

    @property
    def success(self):
        return self.lift["target"] > self.lift_thresh and not self.distractor_lifted_ever

    def signals(self):
        return dict(checker_version=self.VERSION, thresholds={"lift_m": self.lift_thresh},
                    grasped_target=bool(self.success), lifted=self.lifted,
                    target_lifted=self.lift["target"] > self.lift_thresh,
                    distractor_lifted_ever=self.distractor_lifted_ever,
                    first_lifted=self.first_lifted,
                    first_distractor_lift_action=self.first_distractor_lift_action,
                    lift_m=dict(self.lift), peak_lift_m=dict(self.peak_lift))


class ArmPickMonitor:
    """At the default thresholds, a lift over 0.05 m is attributed to the
    strictly closer tool center point if it is less than 0.20 m from the cube.
    Success requires a current lift by the instructed arm. A lift attributed
    to the other arm at any physics step permanently invalidates the episode.
    """

    VERSION = "target-arm-only-lift-v2"
    LIFT_THRESH = 0.05
    NEAR_TCP = 0.20

    def __init__(self, arm, lift_thresh=LIFT_THRESH, near_tcp=NEAR_TCP):
        self.arm = arm
        self.other_arm = "right" if arm == "left" else "left"
        self.lift_thresh = lift_thresh
        self.near_tcp = near_tcp
        self.lift_delta = 0.0
        self.d_cmd = self.d_other = None
        self.arm_match = False
        self.lifted = False
        self.lifted_by = None
        self.first_lifted_arm = None
        self.wrong_arm_lifted_ever = False
        self.first_wrong_arm_lift_action = None

    def observe(self, lift_delta, d_cmd, d_other, action_count=0):
        self.lift_delta = float(lift_delta)
        self.d_cmd, self.d_other = float(d_cmd), float(d_other)
        self.lifted = self.lift_delta > self.lift_thresh
        self.arm_match = self.d_cmd < self.near_tcp and self.d_cmd < self.d_other
        other_match = self.d_other < self.near_tcp and self.d_other < self.d_cmd
        self.lifted_by = None
        if self.lifted:
            if self.arm_match:
                self.lifted_by = self.arm
            elif other_match:
                self.lifted_by = self.other_arm
                if not self.wrong_arm_lifted_ever:
                    self.first_wrong_arm_lift_action = int(action_count)
                self.wrong_arm_lifted_ever = True
        if self.first_lifted_arm is None and self.lifted_by is not None:
            self.first_lifted_arm = self.lifted_by

    @property
    def success(self):
        return self.lifted and self.arm_match and not self.wrong_arm_lifted_ever

    def signals(self):
        return dict(arm=self.arm, arm_match=self.arm_match, lifted=self.lifted,
                    lift_delta=self.lift_delta, dist_cmd_tcp=self.d_cmd,
                    dist_other_tcp=self.d_other, checker_version=self.VERSION,
                    thresholds={"lift_m": self.lift_thresh, "near_tcp_m": self.near_tcp},
                    lifted_by=self.lifted_by, first_lifted_arm=self.first_lifted_arm,
                    wrong_arm_lifted_ever=self.wrong_arm_lifted_ever,
                    first_wrong_arm_lift_action=self.first_wrong_arm_lift_action,
                    target_arm_only_success=self.success)
