"""Prototype v3.1 of the ratio-invariant jump measure, hardened against the
attack scenarios the analysis agents found: held anticipatory crouch, pitched
camera + brisk step, fast shallow lean at a low camera, rapid hops, hopping off
furniture, sitting. Driven by a realistic motion model (countermovement crouch
with torso pitch, extension, ballistic flight with tuck, landing crouch)
projected through a pinhole camera with tilt, low mounting, barrel distortion,
tracker lag, and jitter. All rates are dt-based so 15 fps behaves like 30.
"""
import math, random

ASPECT = 16 / 9
TAN_V, TAN_H = 0.416, 0.74          # frame spans 3.7 m x 2.08 m at 2.5 m
SHOULDER_HALF, HIP_HALF, TORSO, HIP_H = 0.22, 0.13, 0.50, 0.95

JUMP_MAX, JUMP_GAIN = 1.2, 1.0
JUMP_TAU_FAST = 0.65     # s; fast baseline: grounded display, absorbs drift
JUMP_TAU_SLOW = 3.3      # s; slow baseline following rises (standing anchor)
JUMP_TAU_SAG = 33.0      # s; slow baseline sagging toward a crouch/sit
JUMP_TAU_SETTLE = 0.16   # s; every baseline while absorbing furniture
JUMP_TAU_VEL = 0.033     # s; rise-velocity smoothing
JUMP_TAKEOFF = 0.06      # m above the slow baseline before a jump can arm
JUMP_MIN_VEL = 0.7       # m/s rise speed
JUMP_SURE = 0.14         # m; this high arms without the velocity gate
JUMP_TOGETHER = 0.5      # shoulders must rise at least this share of hip rise
JUMP_HY_DROP = 0.02      # the hip must also rise in raw pixels (kills lean fakes)
JUMP_DIST_RATE = 0.25    # /s; veto arming while apparent distance is changing
JUMP_VIS_MIN = 0.45      # torso landmark visibility needed to arm (frame-edge lenient)
JUMP_LAND = 0.04         # m; below this = landed
JUMP_FALL_VEL = -0.5     # m/s; descent fast enough to mark "falling"
JUMP_LAND_VEL = -0.1     # m/s; falling then slower than this near ground = landed
JUMP_LAND_NEAR = 0.12    # m; "near ground" for the velocity landing
JUMP_FLIGHT_MAX = 1.0    # s; longer than gravity allows = furniture
JUMP_DOWN_BIG = -0.15    # m; this far below baseline...
JUMP_DOWN_SUSTAIN = 2.0  # ...for this long = you stepped down; absorb fast
JUMP_VEL_MAX = 4.5       # m/s; no human launches faster — a camera bump does
JUMP_RISE_MIN = 2        # consecutive rising frames before any arm
JUMP_RISE_STEP = 0.008   # m/frame that counts as "rising"
JUMP_LEG_STAND = 0.9     # legs count as extended above this share of your own
                         # standing length. Genuinely standing on lower ground
                         # is ~1.0; any crouch deep enough to trip DOWN_BIG
                         # shortens the legs by that same 0.15+ m (<= ~0.83).
JUMP_LEAD = 0.09         # s; phase-advance of the DISPLAYED lift, cancelling
                         # camera + inference latency. Airborne it is the exact
                         # ballistic advance lift + v*L - g/2*L^2 = lift(t+L);
                         # grounded it engages only for launch-fast rises.
JUMP_LEAD_BALLISTIC = 0.5 * 9.81 * JUMP_LEAD * JUMP_LEAD
JUMP_LEAD_GROUND_VEL = 1.2  # m/s; grounded lead only for launch-speed rises
JUMP_LEAD_VEL_MAX = 3.5     # m/s; clamp so a glitch spike cannot catapult it
JUMP_LEG_DECAY = 0.005   # m/s decay of the standing-leg reference


def k_of(dt, tau):
    return 1 - math.exp(-dt / tau)


class JumpV31:
    def __init__(self):
        self.hip_fast = self.hip_slow = self.sh_slow = self.hy_slow = None
        self.span_m = 0.0
        self.air = 0.0
        self.vel = 0.0
        self.prev_hip = None
        self.prev_scale = None
        self.dist_rate = 0.0
        self.span_arm = 0.0
        self.falling = False
        self.settling = False
        self.down_time = 0.0
        self.down_absorb = False
        self.leg_ref = 0.0   # running standing leg length (decaying max)
        self.rise = 0        # consecutive rising frames
        self.rearm = True    # cleared at flight end until back near baseline
        self.lift = 0.0

    def update(self, norm, world, aspect, dt, vis=1.0, leg_ext=None):
        ls, rs, lh, rh = norm["ls"], norm["rs"], norm["lh"], norm["rh"]
        sy = (ls[1] + rs[1]) / 2
        hy = (lh[1] + rh[1]) / 2
        # Raising one knee hikes that side's hip and drags the MIDPOINT up —
        # which read as the body rising and hovered the avatar. The lower hip
        # on screen (max y) is the side still tracking true body height, and
        # unlike a one-leg veto it keeps one-footed hops working: there the
        # standing side rises WITH the body.
        hy_low = max(lh[1], rh[1])
        sx, hx = (ls[0] + rs[0]) / 2, (lh[0] + rh[0]) / 2
        img_sh = math.hypot((ls[0] - rs[0]) * aspect, ls[1] - rs[1])
        img_to = math.hypot((sx - hx) * aspect, sy - hy)
        span = img_sh + img_to
        if span < 1e-4:
            self.lift = 0.0
            return

        wls, wrs, wlh, wrh = world["ls"], world["rs"], world["lh"], world["rh"]
        w_sh = math.hypot(wls[0] - wrs[0], wls[1] - wrs[1])
        w_to = math.hypot((wls[0] + wrs[0]) / 2 - (wlh[0] + wrh[0]) / 2,
                          (wls[1] + wrs[1]) / 2 - (wlh[1] + wrh[1]) / 2)
        wspan = w_sh + w_to
        if not (0.2 < wspan < 2.0):
            self.lift = 0.0
            return
        self.span_m = self.span_m + k_of(dt, 1.0) * (wspan - self.span_m) if self.span_m else wspan

        # Apparent distance proxy: pitch/yaw cancel in the quotient, so this
        # moves only when you genuinely approach or retreat.
        scale = span / wspan
        if self.prev_scale:
            r = math.log(scale / self.prev_scale) / dt
            self.dist_rate += k_of(dt, 0.1) * (r - self.dist_rate)
        self.prev_scale = scale

        span_use = self.span_arm if self.air > 0 else span
        hip = (hy_low - 0.5) / span_use
        sh = (sy - 0.5) / span_use

        if self.hip_fast is None:
            self.hip_fast = self.hip_slow = hip
            self.sh_slow = sh
            self.hy_slow = hy_low
            self.prev_hip = hip
            self.vel = self.air = self.down_time = 0.0
            self.falling = self.settling = False
            self.rise = 0
            self.rearm = True
            self.lift = 0.0
            return

        S = self.span_m
        self.vel += k_of(dt, JUMP_TAU_VEL) * ((self.prev_hip - hip) * S / dt - self.vel)
        # A real launch rises over several frames; a bumped camera steps in one.
        self.rise = self.rise + 1 if (self.prev_hip - hip) * S > JUMP_RISE_STEP else 0
        self.prev_hip = hip

        raw_fast = (self.hip_fast - hip) * S
        raw_slow = (self.hip_slow - hip) * S
        sh_raw = (self.sh_slow - sh) * S
        vel_c = max(-JUMP_LEAD_VEL_MAX, min(JUMP_LEAD_VEL_MAX, self.vel))
        lead_air = vel_c * JUMP_LEAD - JUMP_LEAD_BALLISTIC
        lead_ground = vel_c * JUMP_LEAD if self.vel > JUMP_LEAD_GROUND_VEL else 0.0

        if self.air > 0:
            self.air += dt
            if self.vel < JUMP_FALL_VEL:
                self.falling = True
            landed = raw_slow < JUMP_LAND or \
                (self.falling and self.vel > JUMP_LAND_VEL and raw_slow < JUMP_LAND_NEAR)
            if not landed and self.air <= JUMP_FLIGHT_MAX:
                self.lift = min(max((raw_slow + lead_air) * JUMP_GAIN, 0.0), JUMP_MAX)
                return
            self.settling = self.air > JUMP_FLIGHT_MAX
            self.air = 0.0
            self.rearm = False   # no re-arm until you come back near baseline

        if raw_slow < JUMP_TAKEOFF:
            self.rearm = True
        arm = (raw_slow > JUMP_TAKEOFF and self.vel > JUMP_MIN_VEL) or raw_slow > JUMP_SURE
        if (arm and sh_raw > JUMP_TOGETHER * raw_slow and not self.settling
                and self.rearm and self.rise >= JUMP_RISE_MIN
                and self.vel < JUMP_VEL_MAX
                and (self.hy_slow - hy_low) > JUMP_HY_DROP
                and abs(self.dist_rate) < JUMP_DIST_RATE
                and vis >= JUMP_VIS_MIN):
            self.air = dt
            self.span_arm = span
            self.falling = False
            self.lift = min(max((raw_slow + lead_air) * JUMP_GAIN, 0.0), JUMP_MAX)
            return

        # Sustained big drop below baseline WITH legs extended = you stepped
        # down off something and are standing at a new floor level. Folded
        # legs mean crouching or sitting, and the standing baseline must hold
        # or standing back up would read as a phantom jump. Legs are compared
        # against your own running standing length — a torso reference was
        # fooled by pitch, which shrinks the planar torso but not the legs.
        if leg_ext is not None:
            self.leg_ref = max(leg_ext, self.leg_ref - dt * JUMP_LEG_DECAY)
        standing = (leg_ext is not None and self.leg_ref > 0.3
                    and leg_ext > JUMP_LEG_STAND * self.leg_ref)
        self.down_time = self.down_time + dt if (raw_slow < JUMP_DOWN_BIG and standing) else 0.0
        if self.down_time > JUMP_DOWN_SUSTAIN:
            self.down_absorb = True          # latched until fully converged,
        if self.down_absorb and raw_slow > -JUMP_LAND:
            self.down_absorb = False         # or later jumps measure half-height

        if self.settling:
            k_fast = k_slow = k_of(dt, JUMP_TAU_SETTLE)
        else:
            k_fast = k_of(dt, JUMP_TAU_FAST)
            if self.down_absorb:
                tau = JUMP_TAU_SETTLE
            elif hip > self.hip_slow:    # hip below baseline: crouch/sit/step-down
                tau = JUMP_TAU_SAG
            else:                        # hip above baseline: follow rises normally
                tau = JUMP_TAU_SLOW
            k_slow = k_of(dt, tau)
        self.hip_fast += k_fast * (hip - self.hip_fast)
        self.hip_slow += k_slow * (hip - self.hip_slow)
        self.sh_slow += k_slow * (sh - self.sh_slow)
        self.hy_slow += k_slow * (hy_low - self.hy_slow)
        if self.settling and raw_slow < JUMP_LAND:
            self.settling = False
        # Grounded display fades while apparent distance is changing: a lunge
        # under a tilted camera reads as a rigid rise, but its distance rate is
        # huge and this factor is back to 1 within ~0.3 s of the step ending —
        # unlike the old size-steadiness gate, it cannot outlive the walk and
        # smother the next jump.
        const_dist = max(0.0, 1 - abs(self.dist_rate) / JUMP_DIST_RATE)
        self.lift = min(max((raw_fast + lead_ground) * const_dist * JUMP_GAIN, 0.0), JUMP_MAX)


# ---------------------------------------------------------------------------
# Camera + body model
# ---------------------------------------------------------------------------
def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Scene:
    def __init__(self, cam_h=1.0, tilt=0.0, barrel=0.0, jitter=0.0, lag=0.0):
        self.cam_h, self.tilt, self.barrel = cam_h, tilt, barrel
        self.jitter, self.lag = jitter, lag
        self._lagged = {}

    def project(self, X, h, z):
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        zc = z * ct + (h - self.cam_h) * st
        uc = (h - self.cam_h) * ct - z * st
        y = 0.5 - uc / (2 * zc * TAN_V)
        x = 0.5 + X / (2 * zc * TAN_H)
        if self.barrel:
            r2 = (x - 0.5) ** 2 + ((y - 0.5) / ASPECT) ** 2
            y = 0.5 + (y - 0.5) * (1 + self.barrel * r2)
            x = 0.5 + (x - 0.5) * (1 + self.barrel * r2)
        return x, y

    def frame(self, d, up, crouch, pitch, yaw, hip_dy=0.0):
        """hip_dy: pelvis tilt — the right hip rides hip_dy metres higher, as
        happens when that knee is raised."""
        j = (lambda: (random.random() - 0.5) * self.jitter) if self.jitter else (lambda: 0.0)
        jw = (lambda: (random.random() - 0.5) * 0.008) if self.jitter else (lambda: 0.0)
        cy, cp = math.cos(yaw), math.cos(pitch)
        hip_h = HIP_H + up - crouch
        sh_h = hip_h + TORSO * cp
        sh_z = d - TORSO * math.sin(pitch)
        pts = {
            "ls": self.project(-SHOULDER_HALF * cy, sh_h, sh_z),
            "rs": self.project(SHOULDER_HALF * cy, sh_h, sh_z),
            "lh": self.project(-HIP_HALF * cy, hip_h, d),
            "rh": self.project(HIP_HALF * cy, hip_h + hip_dy, d),
        }
        norm = {}
        for k, (x, y) in pts.items():
            x, y = x + j(), y + j()
            if self.lag:
                px, py = self._lagged.get(k, (x, y))
                x, y = px + self.lag * (x - px), py + self.lag * (y - py)
                self._lagged[k] = (x, y)
            norm[k] = (x, y)
        world = {
            "ls": (-SHOULDER_HALF * cy + jw(), TORSO * cp + jw()),
            "rs": (SHOULDER_HALF * cy + jw(), TORSO * cp + jw()),
            "lh": (-HIP_HALF * cy + jw(), jw()),
            "rh": (HIP_HALF * cy + jw(), hip_dy + jw()),
        }
        return norm, world


# ---------------------------------------------------------------------------
# Motion profiles: t -> (d, up, crouch, pitch, yaw)
# ---------------------------------------------------------------------------
def jump_motion(t, d, h, hold=0.0):
    """Stand 1 s, optional held crouch, countermovement, flight, landing."""
    C = 0.3 * h + 0.10
    T = 2 * math.sqrt(2 * h / 9.81)
    t0 = 1.0
    t1 = t0 + 0.3 + hold        # crouch (optionally held)
    t2 = t1 + 0.15              # extension -> liftoff
    t3 = t2 + T                 # touchdown
    if t < t0:
        return d, 0, 0, 0, 0
    if t < t1:
        k = smoothstep((t - t0) / 0.3)
        return d, 0, C * k, math.radians(35) * k, 0
    if t < t2:
        k = smoothstep((t - t1) / (t2 - t1))
        return d, 0, C * (1 - k), math.radians(35) * (1 - k), 0
    if t < t3:
        s = t - t2
        up = 4 * h * s * (T - s) / (T * T)
        return d, up, 0, math.radians(10) * math.sin(math.pi * s / T), 0
    if t < t3 + 0.25:
        k = math.sin(math.pi * (t - t3) / 0.25)
        return d, 0, 0.15 * k, math.radians(18) * k, 0
    return d, 0, 0, 0, 0


def jump_profile(d, h, hold=0.0):
    return lambda t: jump_motion(t, d, h, hold)


def hops_profile(d, h, n, gap=0.15):
    T = 2 * math.sqrt(2 * h / 9.81)
    cycle = 0.3 + 0.15 + T + gap

    def f(t):
        if t < 1.0:
            return d, 0, 0, 0, 0
        s = (t - 1.0) % cycle
        i = int((t - 1.0) / cycle)
        if i >= n:
            return d, 0, 0, 0, 0
        return jump_motion(s + 1.0, d, h)
    return f


def walk_profile(d0, d1, secs=2.0):
    return lambda t: (d0 + min(max(t - 1, 0), secs) * (d1 - d0) / secs, 0, 0, 0, 0)


def step_then_jump_profile(h, gap):
    """THE real-world pattern the old algorithm failed on: step 0.6 m into
    position, pause `gap` seconds, jump. The step ends at t=1.4."""
    def f(t):
        if t < 1.0:
            return 2.6, 0, 0, 0, 0
        if t < 1.4:
            return 2.6 - 0.6 * smoothstep((t - 1) / 0.4), 0, 0, 0, 0
        return jump_motion(t - 1.4 - gap + 1.0, 2.0, h)
    return f


def step_in_profile(t):
    """Brisk 0.5 m step toward the camera in 0.35 s."""
    k = smoothstep((t - 1) / 0.35)
    return 2.5 - 0.5 * k, 0, 0, 0, 0


def lean_profile(t):
    """Fast shallow lean: 45 deg in 0.3 s, hold, return."""
    if t < 1: k = 0.0
    elif t < 1.3: k = smoothstep((t - 1) / 0.3)
    elif t < 2.5: k = 1.0
    elif t < 3: k = 1 - smoothstep((t - 2.5) / 0.5)
    else: k = 0.0
    return 2.2, 0, 0.05 * k, math.radians(45) * k, 0


def bend_profile(t):
    k = smoothstep((t - 1) / 0.4)
    return 2.2, 0, 0.10 * k, math.radians(70) * k, 0


def stand_up_profile(t):
    k = smoothstep((t - 1) / 0.5)
    return 2.5, 0, 0.45 * (1 - k), math.radians(25) * (1 - k), 0


def sit_stand_profile(t):
    """Sit (crouch 0.45) from t=1..5, brisk stand over 0.5 s, then stand."""
    if t < 1: c = 0.0
    elif t < 1.6: c = 0.45 * smoothstep((t - 1) / 0.6)
    elif t < 5: c = 0.45
    elif t < 5.5: c = 0.45 * (1 - smoothstep((t - 5) / 0.5))
    else: c = 0.0
    return 2.5, 0, c, math.radians(25) * (c / 0.45), 0


def box_profile(t):
    """Start on a 0.4 m box; hop down at t=3; jump 0.25 m at t=9."""
    if t < 3:
        return 2.5, 0.4, 0, 0, 0
    if t < 3.3:
        k = smoothstep((t - 3) / 0.3)
        return 2.5, 0.4 * (1 - k), 0, 0, 0
    if t < 9:
        return 2.5, 0, 0, 0, 0
    return jump_motion(t - 8.0, 2.5, 0.25)


def knee_raise_profile(t):
    """Lift one knee fast, hold 2.5 s, lower. The raised-side hip hikes 0.06 m
    (the reported bug: the hip MIDPOINT rise hovered the whole avatar) while
    the body genuinely rises only 0.02 m from straightening."""
    if t < 1: k = 0.0
    elif t < 1.25: k = smoothstep((t - 1) / 0.25)
    elif t < 3.75: k = 1.0
    elif t < 4.05: k = 1 - smoothstep((t - 3.75) / 0.3)
    else: k = 0.0
    return 2.5, 0.02 * k, 0, 0, 0, 0.06 * k


def march_profile(t):
    """March in place at ~1.2 Hz: alternating hip hike, small genuine bob."""
    if t < 1:
        return 2.5, 0, 0, 0, 0, 0
    ph = math.sin(2 * math.pi * 1.2 * (t - 1))
    return 2.5, 0.012 * abs(ph), 0, 0, 0, 0.05 * ph


def hop_one_leg_profile(t):
    """A 0.3 m hop off ONE foot: pelvis stays tilted through launch and
    flight. Must still register — the standing-side hip rises with the body."""
    d, up, crouch, pitch, yaw = jump_motion(t, 2.5, 0.30)
    tilt = 0.05 if 1.0 <= t <= 2.4 else 0.0
    return d, up, crouch, pitch, yaw, tilt


def tucked_jump_profile(t):
    """Two-leg jump with an asymmetric mid-flight tuck tilting the pelvis."""
    d, up, crouch, pitch, yaw = jump_motion(t, 2.5, 0.30)
    T = 2 * math.sqrt(2 * 0.30 / 9.81)
    s = t - 1.45
    tilt = 0.05 * math.sin(math.pi * s / T) if 0 <= s <= T else 0.0
    return d, up, crouch, pitch, yaw, tilt


def turn_profile(t):
    if t < 1: yaw = 0.0
    elif t < 1.5: yaw = math.radians(80) * smoothstep((t - 1) / 0.5)
    elif t < 2.5: yaw = math.radians(80)
    elif t < 3: yaw = math.radians(80) * (1 - smoothstep((t - 2.5) / 0.5))
    else: yaw = 0.0
    return 2.5, 0, 0, 0, yaw


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run(profile, secs, scene, fps=30):
    """Returns (peak, final, armed_segments, peak_after_t8). Segments are
    [start, end, peak] per contiguous armed interval — the earlier armed-flag
    reduction hid a double-fire inside a passing case."""
    jm = JumpV31()
    dt = 1 / fps
    peak, segs = 0.0, []
    peak_late = 0.0                     # peak after t=8 (for the box case)
    air_prev = 0.0
    for i in range(int(secs * fps)):
        t = i / fps
        state = profile(t)
        d, up, crouch, pitch, yaw = state[:5]
        hip_dy = state[5] if len(state) > 5 else 0.0
        n, w = scene.frame(d, up, crouch, pitch, yaw, hip_dy)
        # World-space leg extension: ~0.88 m standing, ~0.5 m crouched/seated.
        leg = (HIP_H - 0.07) - crouch * 0.85
        jm.update(n, w, ASPECT, dt, leg_ext=leg)
        peak = max(peak, jm.lift)
        if t > 8:
            peak_late = max(peak_late, jm.lift)
        if jm.air > 0:
            if air_prev == 0:
                segs.append([t, t, jm.lift])
            segs[-1][1] = t
            segs[-1][2] = max(segs[-1][2], jm.lift)
        air_prev = jm.air
    return peak, jm.lift, segs, peak_late


def main():
    random.seed(11)
    plain = dict(jitter=0.003)
    rows = []

    def case(name, profile, secs, scene_kw, fps=30, want=None, quiet=False,
             final_max=0.03, use_late=False, segs_want=0):
        p, f, segs, pl = run(profile, secs, Scene(**scene_kw), fps)
        peak = pl if use_late else p
        if quiet:
            ok = peak <= 0.06 and f <= final_max
            tgt = "quiet"
        else:
            lo, hi = want
            ok = lo <= peak <= hi and f <= final_max
            tgt = f"{lo:.2f}-{hi:.2f}"
        ok = ok and len(segs) == segs_want   # exactly the scripted armings
        rows.append((name, tgt, peak, f, f"{len(segs)}/{segs_want}",
                     "ok" if ok else "FAIL"))

    for h in (0.15, 0.25, 0.40, 0.60):
        for d in (2.0, 3.0):
            case(f"jump {h:.2f}m @ {d:.1f}m", jump_profile(d, h), 4.5, plain,
                 want=(h * 0.75, h * 1.3), segs_want=1)
    case("jump 0.25m, low cam+tilt", jump_profile(2.5, 0.25), 4.5,
         dict(cam_h=0.5, tilt=math.radians(12), jitter=0.003), want=(0.15, 0.38),
         segs_want=1)
    case("jump 0.25m, 15 fps", jump_profile(2.5, 0.25), 4.5, plain, fps=15,
         want=(0.14, 0.35), segs_want=1)
    case("jump 0.25m, tracker lag", jump_profile(2.5, 0.25), 4.5,
         dict(jitter=0.003, lag=0.5), want=(0.13, 0.35), segs_want=1)
    case("jump 0.25m, heavy smear", jump_profile(2.5, 0.25), 4.5,
         dict(jitter=0.003, lag=0.3), fps=20, want=(0.10, 0.35), segs_want=1)
    case("HELD-crouch 4s jump 0.3m", jump_profile(2.5, 0.30, hold=4.0), 9, plain,
         want=(0.21, 0.45), segs_want=1)
    case("step in, 0.5s gap, jump .25", step_then_jump_profile(0.25, 0.5), 5, plain,
         want=(0.19, 0.33), segs_want=1)
    case("step in, 0.3s gap, jump .25", step_then_jump_profile(0.25, 0.3), 5, plain,
         want=(0.15, 0.33), segs_want=1)
    case("step in, 1.0s gap, jump .15", step_then_jump_profile(0.15, 1.0), 5, plain,
         want=(0.11, 0.20), segs_want=1)
    case("3 rapid hops 0.25m", hops_profile(2.5, 0.25, 3), 6, plain,
         want=(0.17, 0.35), segs_want=3)
    case("walk back 2.5->3.5m", walk_profile(2.5, 3.5), 5, plain, quiet=True)
    case("walk in 2.5->1.5m", walk_profile(2.5, 1.5), 5, plain, quiet=True)
    case("walk back, barrel -0.15", walk_profile(2.5, 3.5), 5,
         dict(jitter=0.003, barrel=-0.15), quiet=True)
    case("brisk step-in, tilt 12deg", step_in_profile, 5,
         dict(tilt=math.radians(12), jitter=0.003), quiet=True)
    case("fast lean 45, low cam", lean_profile, 5, dict(cam_h=0.5, jitter=0.003),
         quiet=True)
    case("bend over, low cam", bend_profile, 5, dict(cam_h=0.5, jitter=0.003),
         quiet=True)
    # Standing up from a real sit genuinely lifts your body ~0.45 m; the fast
    # display mirrors it and decays. What must NOT happen: arming (the slow
    # baseline holds at standing height) or a lasting offset.
    case("sit 4s + brisk stand", sit_stand_profile, 9, plain, want=(0.0, 0.45),
         final_max=0.05)
    # Cold start while seated: the baseline can only seed at seat height, so a
    # brisk stand arms once by design and the flight timeout absorbs it.
    case("stand up from chair", stand_up_profile, 6, plain, want=(0.0, 0.6),
         final_max=0.05, segs_want=1)
    case("hop off box, jump later", box_profile, 13, plain, want=(0.17, 0.35),
         final_max=0.05, use_late=True, segs_want=1)
    case("raise one knee, hold 2.5s", knee_raise_profile, 6, plain, quiet=True)
    case("march in place 5s", march_profile, 6, plain, quiet=True)
    case("hop 0.3m off ONE foot", hop_one_leg_profile, 4.5, plain,
         want=(0.21, 0.42), segs_want=1)
    case("tucked one-leg jump 0.3m", tucked_jump_profile, 4.5, plain,
         want=(0.22, 0.40), segs_want=1)
    case("turn sideways + back", turn_profile, 5, plain, quiet=True)
    case("stand still + jitter", lambda t: (2.5, 0, 0, 0, 0), 5, plain, quiet=True)

    w = max(len(r[0]) for r in rows)
    print(f"{'scenario':<{w}}  {'target':>9}  {'peak':>6}  {'final':>6}  segs  result")
    for name, tgt, p, f, a, res in rows:
        print(f"{name:<{w}}  {tgt:>9}  {p:6.3f}  {f:6.3f}  {a:>4}  {res}")
    fails = sum(r[5] != "ok" for r in rows)
    print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILURES'}")


def latency_report():
    """Simulate a 100 ms camera+inference delay on a 0.3 m jump and measure
    when the DISPLAYED peak occurs vs the person's TRUE peak."""
    global JUMP_LEAD
    delay = 0.10
    for label, lead in (("without lead", 0.0), (f"with lead {0.09:.2f}s", 0.09)):
        old = JUMP_LEAD
        JUMP_LEAD = lead
        jm = Jump = JumpV31()
        sc = Scene(jitter=0.003)
        dt = 1 / 30
        best_t, best_lift = 0.0, -1.0
        true_peak_t = 1.45 + math.sqrt(2 * 0.30 / 9.81)   # apex of the real arc
        for i in range(int(4.5 / dt)):
            t = i * dt
            d, up, crouch, pitch, yaw = jump_motion(max(t - delay, 0.0), 2.5, 0.30)[:5]
            n, w = sc.frame(d, up, crouch, pitch, yaw)
            leg = (HIP_H - 0.07) - crouch * 0.85
            jm.update(n, w, ASPECT, dt, leg_ext=leg)
            if jm.lift > best_lift:
                best_lift, best_t = jm.lift, t
        JUMP_LEAD = old
        print(f"  {label:<18} displayed peak at t={best_t:.3f}  true peak t={true_peak_t:.3f}"
              f"  -> avatar late by {(best_t - true_peak_t) * 1000:5.0f} ms  (peak {best_lift:.3f} m)")


if __name__ == "__main__":
    main()
    print("\nlatency vs a simulated 100 ms pipeline delay:")
    latency_report()
