"""Attack suite for JumpV31: novel composite scenarios the author's 28-case
suite does not cover. The detector code is copied verbatim from proto_jump.py.
Scene.frame gains two backward-compatible extensions (lateral body offset and
per-person proportions) so the new scenarios can be expressed; the original
suite still runs unchanged first as a regression check that the extensions
did not disturb it.

Failure definition (from the tasking):
  - a real jump reading under 60% or over 160% of true height
  - a phantom ARMED jump on a non-jump
  - a lasting (final) offset over 0.05 m
Transient unarmed display bobs under 0.1 m on genuine body rises are
acceptable by design (they are reported as notes, not failures).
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
JUMP_VIS_MIN = 0.55      # torso landmark visibility needed to arm
JUMP_LAND = 0.04         # m; below this = landed
JUMP_FALL_VEL = -0.5     # m/s; descent fast enough to mark "falling"
JUMP_LAND_VEL = -0.1     # m/s; falling then slower than this near ground = landed
JUMP_LAND_NEAR = 0.12    # m; "near ground" for the velocity landing
JUMP_FLIGHT_MAX = 1.0    # s; longer than gravity allows = furniture
JUMP_DOWN_BIG = -0.15    # m; this far below baseline...
JUMP_DOWN_SUSTAIN = 2.0  # ...for this long = you stepped down; absorb fast


def k_of(dt, tau):
    return 1 - math.exp(-dt / tau)


# Detector imported from the single source of truth (now includes the
# camera-bump rise gates, self-referenced standing-leg test, and the
# post-landing refractory added in response to this suite's findings).
from proto_jump import JumpV31, k_of as _k_of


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

    def frame(self, d, up, crouch, pitch, yaw, lat=0.0, props=None):
        # lat: lateral body offset in metres (image projection only — pose
        # "world landmarks" are body-centred, so they must not see it).
        # props: (shoulder_half, hip_half, torso) overriding the default body.
        sh_half, hip_half, torso = props if props else (SHOULDER_HALF, HIP_HALF, TORSO)
        j = (lambda: (random.random() - 0.5) * self.jitter) if self.jitter else (lambda: 0.0)
        jw = (lambda: (random.random() - 0.5) * 0.008) if self.jitter else (lambda: 0.0)
        cy, cp = math.cos(yaw), math.cos(pitch)
        hip_h = HIP_H + up - crouch
        sh_h = hip_h + torso * cp
        sh_z = d - torso * math.sin(pitch)
        pts = {
            "ls": self.project(lat - sh_half * cy, sh_h, sh_z),
            "rs": self.project(lat + sh_half * cy, sh_h, sh_z),
            "lh": self.project(lat - hip_half * cy, hip_h, d),
            "rh": self.project(lat + hip_half * cy, hip_h, d),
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
            "ls": (-sh_half * cy + jw(), torso * cp + jw()),
            "rs": (sh_half * cy + jw(), torso * cp + jw()),
            "lh": (-hip_half * cy + jw(), jw()),
            "rh": (hip_half * cy + jw(), jw()),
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


def turn_profile(t):
    if t < 1: yaw = 0.0
    elif t < 1.5: yaw = math.radians(80) * smoothstep((t - 1) / 0.5)
    elif t < 2.5: yaw = math.radians(80)
    elif t < 3: yaw = math.radians(80) * (1 - smoothstep((t - 2.5) / 0.5))
    else: yaw = 0.0
    return 2.5, 0, 0, 0, yaw


# ---------------------------------------------------------------------------
# Original runner + original 28-case suite (regression check)
# ---------------------------------------------------------------------------
def run(profile, secs, scene, fps=30):
    jm = JumpV31()
    dt = 1 / fps
    peak, armed = 0.0, False
    peak_late = 0.0                     # peak after t=8 (for the box case)
    for i in range(int(secs * fps)):
        t = i / fps
        d, up, crouch, pitch, yaw = profile(t)
        n, w = scene.frame(d, up, crouch, pitch, yaw)
        # World-space leg extension: ~0.88 m standing, ~0.5 m crouched/seated.
        leg = (HIP_H - 0.07) - crouch * 0.85
        jm.update(n, w, ASPECT, dt, leg_ext=leg)
        peak = max(peak, jm.lift)
        if t > 8:
            peak_late = max(peak_late, jm.lift)
        armed = armed or jm.air > 0
    return peak, jm.lift, armed, peak_late


def original_main():
    random.seed(11)
    plain = dict(jitter=0.003)
    rows = []

    def case(name, profile, secs, scene_kw, fps=30, want=None, quiet=False,
             final_max=0.03, use_late=False):
        p, f, a, pl = run(profile, secs, Scene(**scene_kw), fps)
        peak = pl if use_late else p
        if quiet:
            ok = peak <= 0.06 and f <= final_max
            tgt = "quiet"
        else:
            lo, hi = want
            ok = lo <= peak <= hi and f <= final_max
            tgt = f"{lo:.2f}-{hi:.2f}"
        rows.append((name, tgt, peak, f, "yes" if a else "no", "ok" if ok else "FAIL"))

    for h in (0.15, 0.25, 0.40, 0.60):
        for d in (2.0, 3.0):
            case(f"jump {h:.2f}m @ {d:.1f}m", jump_profile(d, h), 4.5, plain,
                 want=(h * 0.75, h * 1.3))
    case("jump 0.25m, low cam+tilt", jump_profile(2.5, 0.25), 4.5,
         dict(cam_h=0.5, tilt=math.radians(12), jitter=0.003), want=(0.15, 0.38))
    case("jump 0.25m, 15 fps", jump_profile(2.5, 0.25), 4.5, plain, fps=15,
         want=(0.14, 0.35))
    case("jump 0.25m, tracker lag", jump_profile(2.5, 0.25), 4.5,
         dict(jitter=0.003, lag=0.5), want=(0.13, 0.35))
    case("jump 0.25m, heavy smear", jump_profile(2.5, 0.25), 4.5,
         dict(jitter=0.003, lag=0.3), fps=20, want=(0.10, 0.35))
    case("HELD-crouch 4s jump 0.3m", jump_profile(2.5, 0.30, hold=4.0), 9, plain,
         want=(0.21, 0.45))
    case("step in, 0.5s gap, jump .25", step_then_jump_profile(0.25, 0.5), 5, plain,
         want=(0.19, 0.33))
    case("step in, 0.3s gap, jump .25", step_then_jump_profile(0.25, 0.3), 5, plain,
         want=(0.15, 0.33))
    case("step in, 1.0s gap, jump .15", step_then_jump_profile(0.15, 1.0), 5, plain,
         want=(0.11, 0.20))
    case("3 rapid hops 0.25m", hops_profile(2.5, 0.25, 3), 6, plain,
         want=(0.17, 0.35))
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
    case("stand up from chair", stand_up_profile, 6, plain, want=(0.0, 0.6),
         final_max=0.05)
    case("hop off box, jump later", box_profile, 13, plain, want=(0.17, 0.35),
         final_max=0.05, use_late=True)
    case("turn sideways + back", turn_profile, 5, plain, quiet=True)
    case("stand still + jitter", lambda t: (2.5, 0, 0, 0, 0), 5, plain, quiet=True)

    w = max(len(r[0]) for r in rows)
    print(f"{'scenario':<{w}}  {'target':>9}  {'peak':>6}  {'final':>6}  armed  result")
    for name, tgt, p, f, a, res in rows:
        print(f"{name:<{w}}  {tgt:>9}  {p:6.3f}  {f:6.3f}  {a:>5}  {res}")
    fails = sum(r[5] != "ok" for r in rows)
    print(f"\nORIGINAL SUITE: {'ALL PASS' if not fails else str(fails) + ' FAILURES'}")
    return fails


# ---------------------------------------------------------------------------
# Attack profiles
# ---------------------------------------------------------------------------
def drift_jump_profile(h, d, lat0, rate):
    """Jump at constant depth while the whole body drifts laterally."""
    def f(t):
        dd, up, c, p, y = jump_motion(t - 1.0, d, h)
        return dict(d=dd, up=up, crouch=c, pitch=p, yaw=y, lat=lat0 + rate * t)
    return f


def bump_jump_profile(t):
    """Stand at 2.5 m; the camera gets knocked at t=3 (via tweak); jump 0.25 m
    with crouch onset at t=6."""
    return jump_motion(t - 5.0, 2.5, 0.25)


def tilt_bump(base_deg, delta_deg, at=3.0):
    def tw(scene, t):
        scene.tilt = math.radians(base_deg + (delta_deg if t >= at else 0.0))
    return tw


def crouchwalk_jump_profile(t):
    """Crouch at t=1, hold the crouch 2 s, walk 0.5 m BACK while crouched
    (t=2.1..3.1), then extend straight into a 0.25 m jump at t=3.3."""
    h = 0.25
    C = 0.3 * h + 0.10
    T = 2 * math.sqrt(2 * h / 9.81)
    d = 2.5 + 0.5 * smoothstep((t - 2.1) / 1.0)
    if t < 1:
        return d, 0, 0, 0, 0
    if t < 1.3:
        k = smoothstep((t - 1) / 0.3)
        return d, 0, C * k, math.radians(35) * k, 0
    if t < 3.3:
        return d, 0, C, math.radians(35), 0
    if t < 3.45:
        k = smoothstep((t - 3.3) / 0.15)
        return d, 0, C * (1 - k), math.radians(35) * (1 - k), 0
    if t < 3.45 + T:
        s = t - 3.45
        return d, 4 * h * s * (T - s) / (T * T), 0, math.radians(10) * math.sin(math.pi * s / T), 0
    if t < 3.45 + T + 0.25:
        k = math.sin(math.pi * (t - 3.45 - T) / 0.25)
        return d, 0, 0.15 * k, math.radians(18) * k, 0
    return d, 0, 0, 0, 0


def kneel_jump_profile(t):
    """Kneel (crouch 0.5, legs folded) for 5 s, stand back up, wait 1 s,
    then jump 0.25 m (crouch onset t=8.1)."""
    if t < 1:
        return 2.5, 0, 0, 0, 0
    if t < 1.6:
        k = smoothstep((t - 1) / 0.6)
        return 2.5, 0, 0.5 * k, math.radians(15) * k, 0
    if t < 6.6:
        return 2.5, 0, 0.5, math.radians(15), 0
    if t < 7.1:
        k = 1 - smoothstep((t - 6.6) / 0.5)
        return 2.5, 0, 0.5 * k, math.radians(15) * k, 0
    return jump_motion(t - 7.1, 2.5, 0.25)


P2 = (0.19, 0.112, 0.46)    # second person: narrower shoulders, shorter torso


def swap_profile(t):
    """Person 1 stands at 2.5 m; at t=3 the tracked body teleports to person 2
    at 3.5 m with different proportions; person 2 jumps 0.25 m at t=8."""
    if t < 3:
        return dict(d=2.5)
    d, up, c, p, y = jump_motion(t - 7.0, 3.5, 0.25)
    return dict(d=d, up=up, crouch=c, pitch=p, yaw=y, props=P2)


def bob_profile(t):
    """Continuous gentle bobbing: 0.05 m peak-to-peak at 1 Hz."""
    return 2.5, 0.025 * (1 - math.cos(2 * math.pi * t)), 0, 0, 0


# ---------------------------------------------------------------------------
# Attack runner: tracks armed events, per-window peaks, phantoms, final offset
# ---------------------------------------------------------------------------
def run_attack(profile, secs, scene, fps=30, tweak=None, windows=()):
    jm = JumpV31()
    dt = 1 / fps
    res = dict(arms=[], ph_arms=[], ph_peak=0.0, out_peak=0.0, peak=0.0,
               win_armed=[0.0] * len(windows), win_any=[0.0] * len(windows))
    prev_air = False
    for i in range(int(secs * fps)):
        t = i / fps
        if tweak:
            tweak(scene, t)
        st = profile(t)
        if isinstance(st, dict):
            d, up = st.get("d", 2.5), st.get("up", 0.0)
            crouch, pitch = st.get("crouch", 0.0), st.get("pitch", 0.0)
            yaw, lat = st.get("yaw", 0.0), st.get("lat", 0.0)
            props = st.get("props")
        else:
            d, up, crouch, pitch, yaw = st
            lat, props = 0.0, None
        n, w = scene.frame(d, up, crouch, pitch, yaw, lat=lat, props=props)
        leg = (HIP_H - 0.07) - crouch * 0.85
        jm.update(n, w, ASPECT, dt, leg_ext=leg)
        air = jm.air > 0
        idx = [j for j, (a, b) in enumerate(windows) if a <= t <= b]
        if air and not prev_air:
            res["arms"].append(round(t, 2))
            if not idx:
                res["ph_arms"].append(round(t, 2))
        prev_air = air
        res["peak"] = max(res["peak"], jm.lift)
        for j in idx:
            res["win_any"][j] = max(res["win_any"][j], jm.lift)
            if air:
                res["win_armed"][j] = max(res["win_armed"][j], jm.lift)
        if not idx:
            if air:
                res["ph_peak"] = max(res["ph_peak"], jm.lift)
            else:
                res["out_peak"] = max(res["out_peak"], jm.lift)
    res["final"] = jm.lift
    return res


def attack_main():
    random.seed(7)
    plain = dict(jitter=0.003)
    rows = []
    total_fails = []

    def case(name, profile, secs, scene_kw, window=None, true_h=None, band=None,
             fps=30, tweak=None, lift_cap=None, final_max=0.05):
        r = run_attack(profile, secs, Scene(**scene_kw), fps=fps, tweak=tweak,
                       windows=[window] if window else [])
        fails, notes = [], []
        if window:
            armed_read = r["win_armed"][0]
            any_read = r["win_any"][0]
            lo, hi = band if band else (0.6 * true_h, 1.6 * true_h)
            armed_in_win = any(window[0] <= a <= window[1] for a in r["arms"])
            if not armed_in_win:
                fails.append(f"real jump never ARMED (display peaked {any_read:.3f})")
            elif not (lo <= armed_read <= hi):
                fails.append(f"jump read {armed_read:.3f}, outside {lo:.3f}-{hi:.3f}")
            meas = f"{armed_read:.3f}" + (f" (disp {any_read:.3f})" if not armed_in_win else "")
            tgt = f"{lo:.2f}-{hi:.2f}"
        else:
            meas = f"{r['peak']:.3f}"
            tgt = "quiet" + (f"<{lift_cap:.2f}" if lift_cap else "")
        if r["ph_arms"]:
            fails.append("PHANTOM armed at t=" + ",".join(f"{a}" for a in r["ph_arms"])
                         + f", phantom lift peak {r['ph_peak']:.3f}")
        if lift_cap is not None and r["peak"] > lift_cap:
            fails.append(f"lift peak {r['peak']:.3f} over cap {lift_cap:.2f}")
        if r["final"] > final_max:
            fails.append(f"lasting final offset {r['final']:.3f} > {final_max:.2f}")
        if r["out_peak"] >= 0.1:
            notes.append(f"unarmed display excursion {r['out_peak']:.3f} outside jump window")
        elif r["out_peak"] >= 0.05:
            notes.append(f"minor unarmed display bob {r['out_peak']:.3f} (OK by design)")
        rows.append((name, tgt, meas, r["final"], r["arms"], fails, notes))
        total_fails.extend((name, f) for f in fails)

    # Windows are TIGHT around the true jump event (arm .. landing + margin) so
    # that a re-arm after the jump has ended counts as a phantom rather than
    # being silently absorbed into the jump window.

    # 1. jump while drifting laterally (d constant)
    case("A1a jump .25 drifting 0.3 m/s, barrel -0.15",
         drift_jump_profile(0.25, 2.5, 0.0, 0.30), 5.0,
         dict(jitter=0.003, barrel=-0.15), window=(2.3, 3.4), true_h=0.25)
    case("A1b jump .25 drift 0.35 m/s, low cam+tilt+barrel",
         drift_jump_profile(0.25, 2.5, -1.4, 0.35), 5.0,
         dict(cam_h=0.6, tilt=math.radians(12), barrel=-0.25, jitter=0.003),
         window=(2.3, 3.4), true_h=0.25)

    # 2. walk in, jump with NO pause
    case("A2a step in, 0.0s gap, jump .25",
         step_then_jump_profile(0.25, 0.0), 5.5, plain,
         window=(1.5, 2.8), true_h=0.25)
    case("A2b step in, 0.1s gap, jump .25",
         step_then_jump_profile(0.25, 0.1), 5.5, plain,
         window=(1.6, 2.9), true_h=0.25)

    # 3. camera bump at t=3 (+5 and -5 deg), stand still, jump at t=6
    case("A3a camera bump +5deg @t=3, jump .25 @t=6",
         bump_jump_profile, 10.5, plain, tweak=tilt_bump(0.0, +5.0),
         window=(6.3, 7.4), true_h=0.25)
    case("A3b camera bump -5deg @t=3, jump .25 @t=6",
         bump_jump_profile, 10.5, plain, tweak=tilt_bump(0.0, -5.0),
         window=(6.3, 7.4), true_h=0.25)

    # 4. crouch-hold 2 s, walk 0.5 m back while crouched, jump 0.25.
    #    Jump lands at ~3.95 (probe); window ends 4.1 so the post-landing
    #    re-arm seen at ~4.13 is judged as the phantom it is.
    case("A4  crouch-hold 2s + walk back crouched, jump .25",
         crouchwalk_jump_profile, 7.5, plain,
         window=(3.4, 4.1), true_h=0.25)
    # 4b. the author's own PASSING held-crouch case, re-judged at segment
    #     level: jump arms 5.5-6.0 (lands ~6.0); anything armed after is
    #     a double-count phantom the original OR-over-the-run harness hides.
    case("A4b author's held-crouch 4s jump .30, segment-level",
         jump_profile(2.5, 0.30, hold=4.0), 9.0, plain,
         window=(5.3, 6.05), true_h=0.30)

    # 5. kneel 5 s (legs folded), stand, wait 1 s, jump 0.25
    case("A5  kneel 5s, stand, wait 1s, jump .25",
         kneel_jump_profile, 12.0, plain,
         window=(8.4, 9.5), true_h=0.25)

    # 6. two-people swap at t=3 (d 2.5->3.5, new proportions), jump at t=8
    case("A6  person swap @t=3 (new body @3.5m), jump .25 @t=8",
         swap_profile, 12.0, plain,
         window=(8.3, 9.5), true_h=0.25, band=(0.15, 0.35))

    # 7. slow continuous bounce 0.05 m at 1 Hz for 10 s
    case("A7  bobbing 0.05m @1Hz, 10s",
         bob_profile, 10.0, plain, lift_cap=0.08)

    w = max(len(r[0]) for r in rows)
    print(f"\n{'attack scenario':<{w}}  {'target':>11}  {'read':>16}  {'final':>6}  arms(t)                verdict")
    for name, tgt, meas, fin, arms, fails, notes in rows:
        av = ",".join(f"{a}" for a in arms) if arms else "-"
        verdict = "ok" if not fails else "FAIL"
        print(f"{name:<{w}}  {tgt:>11}  {meas:>16}  {fin:6.3f}  {av:<21}  {verdict}")
        for f in fails:
            print(f"{'':<{w}}      FAIL: {f}")
        for nt in notes:
            print(f"{'':<{w}}      note: {nt}")
    print(f"\nATTACK SUITE: {'ALL PASS' if not total_fails else str(len(total_fails)) + ' FAILURE(S)'}")
    return total_fails


if __name__ == "__main__":
    orig_fails = original_main()
    attack_fails = attack_main()
