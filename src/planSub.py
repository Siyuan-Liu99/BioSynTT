import numpy as np


def normal_to_quat(n, up_hint=np.array([0, 0, -1.0])):
    n = np.asarray(n, dtype=float); n /= (np.linalg.norm(n) + 1e-12)
    up = np.asarray(up_hint, dtype=float)
    if np.linalg.norm(up) < 1e-9: up = np.array([0,0,-1.0])
    x = np.cross(up, n)
    if np.linalg.norm(x) < 1e-6:
        up = np.array([0,1.0,0]); x = np.cross(up, n)
    x /= (np.linalg.norm(x) + 1e-12)
    y = np.cross(n, x)
    R = np.stack([x, y, n], axis=1)
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        w = 0.25*S; xq = (R[2,1]-R[1,2])/S; yq = (R[0,2]-R[2,0])/S; zq = (R[1,0]-R[0,1])/S
    else:
        if (R[0,0] > R[1,1]) and (R[0,0] > R[2,2]):
            S = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
            w = (R[2,1]-R[1,2])/S; xq = 0.25*S; yq = (R[0,1]+R[1,0])/S; zq = (R[0,2]+R[2,0])/S
        elif R[1,1] > R[2,2]:
            S = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
            w = (R[0,2]-R[2,0])/S; xq = (R[0,1]+R[1,0])/S; yq = 0.25*S; zq = (R[1,2]+R[2,1])/S
        else:
            S = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
            w = (R[1,0]-R[0,1])/S; xq = (R[0,2]+R[2,0])/S; yq = (R[1,2]+R[2,1])/S; zq = 0.25*S
    q = np.array([w, xq, yq, zq], dtype=float); q /= (np.linalg.norm(q) + 1e-12)
    return q

def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y - z*w),  2*(x*z + y*w)],
        [  2*(x*y + z*w), 1-2*(x*x+z*z),  2*(y*z - x*w)],
        [  2*(x*z - y*w), 2*(y*z + x*w),  1-2*(x*x+y*y)]
    ], dtype=float)


def _closest_point_in_ranges(p, xr, yr, zr):
    """将点p裁剪到给定的x/y/z范围内，返回裁剪后的点。"""
    x = np.clip(p[0], xr[0], xr[1])
    y = np.clip(p[1], yr[0], yr[1])
    z = np.clip(p[2], zr[0], zr[1])
    return np.array([x, y, z], dtype=float)

def _state_when_x_reaches(
    x0, v0, x_goal=1.6,
    g=np.array([0,0,-9.81]),
    z_table=0.795,
    elasticity=0.965,
    tangent_decay=0.991,
    control_dt=0.01,
    frame_skip=5
):
    x = np.asarray(x0, dtype=float).copy()
    v = np.asarray(v0, dtype=float).copy()
    g = np.asarray(g,  dtype=float)
    h = control_dt / frame_skip
    bounced = False
    t = 0.0

    def solve_bounce_time(x, v, dt, tol=1e-9):
        az = 0.5 * g[2]; bz = v[2]; cz = x[2] - z_table
        if abs(az) < 1e-16:
            if abs(bz) < 1e-16: return None
            s = -cz / bz
            return s if (s > 1e-12 and s <= dt + max(tol, 1e-12)) else None
        disc = bz*bz - 4.0*az*cz
        if disc < -1e-12: return None
        if disc < 0.0: disc = 0.0
        sqrt_disc = np.sqrt(disc)
        s1 = (-bz - sqrt_disc) / (2.0*az)
        s2 = (-bz + sqrt_disc) / (2.0*az)
        cand = [s for s in (s1, s2) if (s > 1e-12 and s <= dt + max(tol, 1e-12))]
        return min(cand) if cand else None

    def solve_x_time(x, v, dt, tol=1e-9):
        vx = v[0]; dx = x_goal - x[0]
        if abs(vx) < 1e-16: return None
        s = dx / vx
        return s if (s > 1e-12 and s <= dt + max(tol, 1e-12)) else None

    steps = 0
    while steps < 200000:
        s_x  = solve_x_time(x, v, h)
        s_tb = None if bounced else solve_bounce_time(x, v, h)
        cand = []
        if s_x  is not None: cand.append(("x",  s_x))
        if s_tb is not None: cand.append(("tb", s_tb))
        if cand:
            kind, s = min(cand, key=lambda kv: kv[1])
            if kind == "x":
                v_at = v + g * s
                x_at = x + v * s + 0.5 * g * (s*s)
                return x_at, v_at, t + s
            else:
                v_minus = v + g * s
                x_hit   = x + v * s + 0.5 * g * (s*s)
                x_hit[2] = z_table
                v_plus = v_minus.copy()
                v_plus[2] = -elasticity * v_minus[2]
                v_plus[0] *= tangent_decay
                v_plus[1] *= tangent_decay
                bounced = True
                rem2 = h - s
                s2 = solve_x_time(x_hit, v_plus, rem2)
                if s2 is not None:
                    v_at = v_plus + g * s2
                    x_at = x_hit + v_plus * s2 + 0.5 * g * (s2*s2)
                    return x_at, v_at, t + s + s2
                v = v_plus + g * rem2
                x = x_hit + v_plus * rem2 + 0.5 * g * (rem2*rem2)
                t += h
                steps += 1
                continue
        v = v + g * h
        x = x + v * h - 0.5 * g * (h*h)
        t += h
        steps += 1
    raise RuntimeError("Did not reach x_goal within max steps.")

def euler_xyz_to_quat(roll, pitch, yaw):
    """XYZ(roll, pitch, yaw) -> 四元数 [w,x,y,z]"""
    cr = np.cos(roll*0.5); sr = np.sin(roll*0.5)
    cp = np.cos(pitch*0.5); sp = np.sin(pitch*0.5)
    cy = np.cos(yaw*0.5);   sy = np.sin(yaw*0.5)
    w = cr*cp*cy + sr*sp*sy
    x = sr*cp*cy - cr*sp*sy
    y = cr*sp*cy + sr*cp*sy
    z = cr*cp*sy - sr*sp*cy
    q = np.array([w,x,y,z], dtype=float)
    q /= (np.linalg.norm(q)+1e-12)
    return q 
 
def plan_contact_hitter(
    x0, v0,
    g=np.array([0,0,-9.81]),
    z_table=0.795,
    elasticity_table=0.965,
    tangent_decay_table=0.991,
    control_dt=0.01, frame_skip=5,
    C_r=0.95,
    ball_radius=0.02,
    clearance=0.003,
    y_thresh=-0.1,
    face_center_local=np.array([-0.06, 0.0, 0.0]),
    p_land=np.array([-0.7, 0.045, 0.8]),
    x_goal_fh=1.6,               
    dt_flight_fh=0.4,
    u_hint_1=np.array([0,  1.57, -1]),
    u_hint_2=np.array([0,  1.57,  0]),
    u_hint_3=np.array([0,  1.57,  0]),
    u_sign_fh=-1.0,
    pelvis_offset_fh=np.array([-0.22, 0.6, 0.0]),
    
    samples_n=31,
):
    x0 = np.asarray(x0, float).copy()
    v0 = np.asarray(v0, float).copy()
    g  = np.asarray(g,  float)
    gx, gy, gz = g

    
    v_close_thresh = 0.15

    
    def first_bounce(x, v):
        az = 0.5*gz; bz = v[2]; cz = x[2] - z_table
        if abs(az) < 1e-12:
            if abs(bz) < 1e-12: return None
            t = -cz / bz
            if t <= 1e-9: return None
        else:
            disc = bz*bz - 4*az*cz
            if disc < 0: return None
            r = np.sqrt(max(disc, 0.0))
            t1 = (-bz - r)/(2*az); t2 = (-bz + r)/(2*az)
            ts = [t for t in (t1, t2) if t > 1e-9]
            if not ts: return None
            t = min(ts)
        v_minus = v + g*t
        p_hit   = x + v*t + 0.5*g*(t*t); p_hit[2] = z_table
        v_plus = v_minus.copy()
        v_plus[2] = -elasticity_table * v_minus[2]
        v_plus[0] *= tangent_decay_table
        v_plus[1] *= tangent_decay_table
        return p_hit, v_plus, t

    def time_to_second_bounce(p_b, v_b):
        az = 0.5*gz; bz = v_b[2]; cz = p_b[2] - z_table
        if abs(az) < 1e-12:
            if abs(bz) < 1e-12: return None
            s = -cz / bz
            return s if s > 1e-9 else None
        disc = bz*bz - 4*az*cz
        if disc < 0: return None
        r = np.sqrt(max(disc,0.0))
        s1 = (-bz - r)/(2*az); s2 = (-bz + r)/(2*az)
        cand = [s for s in (s1, s2) if s > 1e-9]
        return min(cand) if cand else None

    def state_from_postbounce_at_x(p_b, v_b, x_goal):
        vx = v_b[0]
        if abs(vx) < 1e-9: return None
        s = (x_goal - p_b[0]) / vx
        if s <= 1e-9: return None
        sb2 = time_to_second_bounce(p_b, v_b)
        if (sb2 is not None) and (s > sb2 - 1e-9): return None
        p = p_b + v_b*s + 0.5*g*(s*s)
        v = v_b + g*s
        return p, v, s

    def choose_hint(py):
        if py > 0.7:  return u_hint_1
        if py < -0.5: return u_hint_3
        return u_hint_2

    def robust_contact_from(p_i, v_i):
        dt_f = dt_flight_fh
        v_o  = (p_land - p_i)/dt_f - 0.5*g*dt_f
        dv   = v_o - v_i
        dvn  = np.linalg.norm(dv)
        if dvn > 1e-7: u = dv / dvn
        else:
            von = np.linalg.norm(v_o)
            if von > 1e-7: u = v_o / von
            else:
                vin = np.linalg.norm(v_i)
                u = (-v_i) / (vin + 1e-12)
        vi_n = float(np.dot(v_i, u))
        vo_n = float(np.dot(v_o, u))
        v_racket_n = (vo_n + C_r*vi_n)/(1.0 + C_r)
        v_racket    = v_racket_n * u
        u_hint = choose_hint(p_i[1])
        racket_quat = normal_to_quat(u_sign_fh * u, up_hint=u_hint)
        R = quat_to_mat(racket_quat)
        ideal_contact     = p_i - (ball_radius + clearance)*u
        face_center_world = R @ face_center_local
        target_pos        = ideal_contact - face_center_world
        target_pelvis     = (target_pos - pelvis_offset_fh)[:2]
        return u, v_racket, racket_quat, target_pos, target_pelvis, v_o

    def solve_time_for_z(p_b, v_b, z_target):
        az = 0.5 * gz; bz = v_b[2]; cz = p_b[2] - z_target
        if abs(az) < 1e-12:
            if abs(bz) < 1e-12: return None
            s = -cz / bz
            return s if s > 1e-9 else None
        disc = bz*bz - 4*az*cz
        if disc < 0: return None
        r = np.sqrt(max(disc, 0.0))
        s1 = (-bz - r)/(2*az); s2 = (-bz + r)/(2*az)
        cand = [s for s in (s1, s2) if s > 1e-9]
        return min(cand) if cand else None

    
    def _maybe_adjust_quat_backward(p_b, v_b, s_start,
                                    p_i, v_i,
                                    target_pos, racket_quat, v_racket, target_pelvis, u, v_o,
                                    aux):
        """
        若当前四元数的 y 分量 (q[2]) > 0.8，则沿同一条反弹后轨迹在更早的时间点搜索，
        找到第一个使 q[2] < 0.7 的击球解；若找不到则原样返回。
        完全不调用/依赖 time_to_second_bounce。
        """
        qy_now = float(racket_quat[2])
        if qy_now <= 0.8:
            return p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, s_start, False

        s_min = 1e-3                     
        if s_start <= s_min + 1e-6:      
            aux.setdefault("quat_y_backward_search", dict())
            aux["quat_y_backward_search"].update(
                dict(triggered=True, found=False, reason="already_at_start",
                     qy_init=qy_now, s_init=float(s_start))
            )
            return p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, s_start, True

        step = 0.005  
        
        n_steps = int(max(1, np.floor((s_start - s_min) / step)))
        found = False
        best = None
        for k in range(1, n_steps + 1):
            s = s_start - k * step
            if s <= s_min: s = s_min
            p2 = p_b + v_b*s + 0.5*g*(s*s)
            v2 = v_b + g*s
            u2, v_r2, q2, tpos2, tpel2, vo2 = robust_contact_from(p2, v2)
            if q2[2] < 0.72:
                found = True
                best = (p2, v2, tpos2, q2, v_r2, tpel2, u2, vo2, s)
                break

        aux.setdefault("quat_y_backward_search", dict())
        if found:
            p2, v2, tpos2, q2, v_r2, tpel2, u2, vo2, s2 = best
            aux["quat_y_backward_search"].update(
                dict(triggered=True, found=True,
                     qy_init=qy_now, qy_new=float(q2[2]),
                     s_init=float(s_start), s_new=float(s2))
            ) 
            return p2, v2, tpos2, q2, v_r2, tpel2, u2, vo2, s2, True
        else:
            aux["quat_y_backward_search"].update(
                dict(triggered=True, found=False,
                     qy_init=qy_now, s_init=float(s_start), s_min=float(s_min), step=step)
            ) 
            return p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, s_start, True

    
    fb = first_bounce(x0, v0)
    if fb is None:
        p_b, v_b, t_b = x0.copy(), v0.copy(), 0.0
    else:
        p_b, v_b, t_b = fb

    
    boxes = [
        ("box_1",
         (1.475-0.05, 1.475+0.05),
         (0.045-0.8,  0.045+0.8),
         (1.125-0.125,1.125+0.125)),
        ("box_2",
         (1.55-0.2,   1.55+0.2),
         (0.1-0.9,    0.1+0.9),
         (1.125-0.2,  1.125+0.2)),
        ("box_3",
         (1.5-0.3,    1.5+0.3),
         (0.1-0.9,    0.1+0.9),
         (1.125-0.2,  1.125+0.3)),
    ]

    def gather_candidates(xr, yr, zr):
        x_min, x_max = xr
        x_grid = np.array([x_min], float) if (x_max <= x_min + 1e-9) else np.linspace(x_min, x_max, samples_n)
        cands = []  # (||v_r||, p_i, v_i, t_rel, u, v_racket, racket_quat, target_pos, target_pelvis, v_o, x_used)
        for xg in x_grid:
            st = state_from_postbounce_at_x(p_b, v_b, xg)
            if st is None:
                continue
            p_i, v_i, t_rel = st
            if (yr[0] <= p_i[1] <= yr[1]) and (zr[0] <= p_i[2] <= zr[1]):
                u, v_racket, racket_quat, target_pos, target_pelvis, v_o = robust_contact_from(p_i, v_i)
                nr = float(np.linalg.norm(v_racket))
                cands.append((nr, p_i, v_i, t_rel, u, v_racket, racket_quat, target_pos, target_pelvis, v_o, xg))
        return cands

    
    c1 = gather_candidates(*boxes[0][1:])
    nz1 = [c for c in c1 if c[0] <= v_close_thresh]
    if nz1:
        best = min(nz1, key=lambda c: c[0]); box_name = boxes[0][0]
        nr, p_i, v_i, t_rel, u, v_racket, racket_quat, target_pos, target_pelvis, v_o, x_used = best
        t_hit = t_b + t_rel; is_forehand = bool(p_i[1] > y_thresh)
        aux = dict(ok=True, mode="in_box_near_zero", box=box_name, x_used=float(x_used),
                   p_hit=p_i, v_in=v_i, u=u, v_racket=v_racket, v_out_desired=v_o,
                   dt_flight_used=dt_flight_fh, t_hit=t_hit, first_bounce_time=t_b,
                   v_close_thresh=v_close_thresh)

        
        p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, t_rel, _ = \
            _maybe_adjust_quat_backward(p_b, v_b, t_rel,
                                        p_i, v_i,
                                        target_pos, racket_quat, v_racket, target_pelvis, u, v_o,
                                        aux)
        t_hit = t_b + t_rel
        is_forehand = bool(p_i[1] > y_thresh)
        aux["p_hit"] = p_i; aux["v_in"] = v_i; aux["u"] = u; aux["v_out_desired"] = v_o; aux["t_hit"] = t_hit

        if v_racket[0] > 0 :
            v_racket = np.zeros_like(v_racket)
            v_racket[0] = -0.00001  
        return target_pos, racket_quat, v_racket, target_pelvis, u, aux, t_hit, is_forehand

    
    c2 = gather_candidates(*boxes[1][1:])
    nz2 = [c for c in c2 if c[0] <= v_close_thresh]
    if nz2:
        best = min(nz2, key=lambda c: c[0]); box_name = boxes[1][0]
        nr, p_i, v_i, t_rel, u, v_racket, racket_quat, target_pos, target_pelvis, v_o, x_used = best
        t_hit = t_b + t_rel; is_forehand = bool(p_i[1] > y_thresh)
        aux = dict(ok=True, mode="in_box_near_zero", box=box_name, x_used=float(x_used),
                   p_hit=p_i, v_in=v_i, u=u, v_racket=v_racket, v_out_desired=v_o,
                   dt_flight_used=dt_flight_fh, t_hit=t_hit, first_bounce_time=t_b,
                   v_close_thresh=v_close_thresh)

        
        p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, t_rel, _ = \
            _maybe_adjust_quat_backward(p_b, v_b, t_rel,
                                        p_i, v_i,
                                        target_pos, racket_quat, v_racket, target_pelvis, u, v_o,
                                        aux)
        t_hit = t_b + t_rel
        is_forehand = bool(p_i[1] > y_thresh)
        aux["p_hit"] = p_i; aux["v_in"] = v_i; aux["u"] = u; aux["v_out_desired"] = v_o; aux["t_hit"] = t_hit

        if v_racket[0] > 0 :
            v_racket = np.zeros_like(v_racket)
            v_racket[0] = -0.00001  
        return target_pos, racket_quat, v_racket, target_pelvis, u, aux, t_hit, is_forehand

    
    c3 = gather_candidates(*boxes[2][1:])
    if c3:
        best = min(c3, key=lambda c: c[0]); box_name = boxes[2][0]
        nr, p_i, v_i, t_rel, u, v_racket, racket_quat, target_pos, target_pelvis, v_o, x_used = best
        t_hit = t_b + t_rel; is_forehand = bool(p_i[1] > y_thresh)
        aux = dict(ok=True, mode="in_box_min", box=box_name, x_used=float(x_used),
                   p_hit=p_i, v_in=v_i, u=u, v_racket=v_racket, v_out_desired=v_o,
                   dt_flight_used=dt_flight_fh, t_hit=t_hit, first_bounce_time=t_b)

        
        p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, t_rel, _ = \
            _maybe_adjust_quat_backward(p_b, v_b, t_rel,
                                        p_i, v_i,
                                        target_pos, racket_quat, v_racket, target_pelvis, u, v_o,
                                        aux)
        t_hit = t_b + t_rel
        is_forehand = bool(p_i[1] > y_thresh)
        aux["p_hit"] = p_i; aux["v_in"] = v_i; aux["u"] = u; aux["v_out_desired"] = v_o; aux["t_hit"] = t_hit

        if v_racket[0] > 0 :
            v_racket = np.zeros_like(v_racket)
            v_racket[0] = -0.00001  
        return target_pos, racket_quat, v_racket, target_pelvis, u, aux, t_hit, is_forehand

    
    for x_fixed in (1.4, 1.2):
        st = state_from_postbounce_at_x(p_b, v_b, x_fixed)
        if st is None:
            continue
        p_i, v_i, t_rel = st
        u, v_racket, racket_quat, target_pos, target_pelvis, v_o = robust_contact_from(p_i, v_i)
        t_hit = t_b + t_rel
        is_forehand = bool(p_i[1] > y_thresh)
        aux = dict(ok=True, mode="fallback_plane", x_used=float(x_fixed),
                   p_hit=p_i, v_in=v_i, u=u, v_racket=v_racket, v_out_desired=v_o,
                   dt_flight_used=dt_flight_fh, t_hit=t_hit, first_bounce_time=t_b)

        
        p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, t_rel, _ = \
            _maybe_adjust_quat_backward(p_b, v_b, t_rel,
                                        p_i, v_i,
                                        target_pos, racket_quat, v_racket, target_pelvis, u, v_o,
                                        aux)
        t_hit = t_b + t_rel
        is_forehand = bool(p_i[1] > y_thresh)
        aux["p_hit"] = p_i; aux["v_in"] = v_i; aux["u"] = u; aux["v_out_desired"] = v_o; aux["t_hit"] = t_hit

        if v_racket[0] > 0 :
            v_racket = np.zeros_like(v_racket)
            v_racket[0] = -0.00001  
        return target_pos, racket_quat, v_racket, target_pelvis, u, aux, t_hit, is_forehand

    
    z_cap = 1.25
    s_cap = solve_time_for_z(p_b, v_b, z_cap)
    sb2   = time_to_second_bounce(p_b, v_b)
    if (s_cap is not None) and (sb2 is None or s_cap < sb2 - 1e-9):
        s_candidate = s_cap
        mode = "postbounce_pick_zcap"
    else:
        s_apex = None
        if gz != 0.0:
            s_apex = -v_b[2]/gz
            if s_apex is not None and s_apex <= 1e-9:
                s_apex = None
        s_candidate = 0.15 if s_apex is None else s_apex
        if (sb2 is not None) and (s_candidate >= sb2 - 1e-9):
            s_candidate = max(1e-3, sb2*0.5)
        mode = "postbounce_pick"

    p_i = p_b + v_b*s_candidate + 0.5*g*(s_candidate**2)
    v_i = v_b + g*s_candidate
    u, v_racket, racket_quat, target_pos, target_pelvis, v_o = robust_contact_from(p_i, v_i)
    t_hit = t_b + s_candidate
    is_forehand = bool(p_i[1] > y_thresh)
    aux = dict(ok=True, mode=mode,
               s_rel=s_candidate, p_hit=p_i, v_in=v_i, u=u, v_racket=v_racket, v_out_desired=v_o,
               dt_flight_used=dt_flight_fh, t_hit=t_hit, first_bounce_time=t_b)

    
    p_i, v_i, target_pos, racket_quat, v_racket, target_pelvis, u, v_o, s_candidate, _ = \
        _maybe_adjust_quat_backward(p_b, v_b, s_candidate,
                                    p_i, v_i,
                                    target_pos, racket_quat, v_racket, target_pelvis, u, v_o,
                                    aux)
    t_hit = t_b + s_candidate
    is_forehand = bool(p_i[1] > y_thresh)
    aux["p_hit"] = p_i; aux["v_in"] = v_i; aux["u"] = u; aux["v_out_desired"] = v_o; aux["t_hit"] = t_hit
    if v_racket[0] > 0 :
        v_racket = np.zeros_like(v_racket)
        v_racket[0] = -0.00001  
    return target_pos, racket_quat, v_racket, target_pelvis, u, aux, t_hit, is_forehand

