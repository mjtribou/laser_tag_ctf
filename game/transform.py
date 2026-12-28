# game/transform.py
import math

# ---- Angles ---------------------------------------------------------------

def wrap_pi(a: float) -> float:
    """Wrap radians into [-pi, pi]."""
    return ((a + math.pi) % (2 * math.pi)) - math.pi

def deg_to_rad(d: float) -> float:
    return math.radians(d)

def rad_to_deg(r: float) -> float:
    return math.degrees(r)

# ---- Panda3D camera/game-space (X right, Y forward, Z up) ----------------
# H (yaw) rotates around +Z; H=0 faces +Y; +H rotates left (CCW).
# P (pitch) rotates around +X; +P looks up.

def heading_forward_xy(yaw_rad: float) -> tuple[float, float]:
    """Forward unit vector in the XY plane for Panda H."""
    sh, ch = math.sin(yaw_rad), math.cos(yaw_rad)
    return (-sh, ch)

def heading_right_xy(yaw_rad: float) -> tuple[float, float]:
    """Right unit vector in the XY plane for Panda H."""
    sh, ch = math.sin(yaw_rad), math.cos(yaw_rad)
    return (ch, sh)

def forward_vector(yaw_rad: float, pitch_rad: float) -> tuple[float, float, float]:
    """
    3D forward with pitch in Panda frame:
      X = -sin(H) * cos(P)
      Y =  cos(H) * cos(P)
      Z =  sin(P)
    """
    sh, ch = math.sin(yaw_rad), math.cos(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    return (-sh * cp, ch * cp, sp)
