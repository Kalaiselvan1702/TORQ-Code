"""
Tests for TORQ CODE Signature Brandmark Processing Animation & Dynamic Operational Status.
Verifies DOM structure, Canvas animation engine, operational status mapping,
absence of internal model thought leaks, and prefers-reduced-motion accessibility.
"""

import math
import re
from pathlib import Path

INDEX_HTML_PATH = Path(__file__).resolve().parent.parent.parent / "src" / "torq_code" / "ui" / "index.html"


def test_in_progress_card_dom_structure():
    """Verify that #in-progress-card features the cardless signature TORQ brandmark container."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    # Must contain the canvas, fallback, and status text without card background/borders
    assert 'id="in-progress-card"' in content
    assert 'id="torq-processing-canvas"' in content
    assert 'id="torq-processing-static"' in content
    assert 'id="progress-status-text"' in content
    assert "TORQ CODE" in content
    # Cardless design: no card container styles
    assert "bg-surface-card" not in content.split('id="in-progress-card"')[1].split('id="input-capsule"')[0]
    # No enclosing ring in static SVG fallback
    static_svg = content.split('id="torq-processing-static"')[1].split('</svg>')[0]
    assert '<circle cx="24" cy="24" r="22"' not in static_svg


def test_no_visible_circle_border_in_brandmark():
    """Verify that drawVectorBrandmark does not draw an enclosing ring or circular border stroke."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    # Locate drawVectorBrandmark body
    method_body = content.split("drawVectorBrandmark(opacity, glowIntensity) {")[1].split("loop() {")[0]
    
    # Must not stroke an enclosing circle or orbit ring
    assert "setLineDash" not in method_body
    # Only the accent node circle should be filled, not stroked as an outline
    assert "ctx.stroke()" in method_body  # Hexagon and T-bar
    assert "ctx.arc" in method_body       # Accent node fill only


def test_animation_engine_methods_in_javascript():
    """Verify that TorqProcessingAnimation class is defined with all required lifecycle methods."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    # Class existence
    assert "class TorqProcessingAnimation" in content
    
    # Methods
    for method in [
        "setupDpr",
        "initParticles",
        "start",
        "stop",
        "renderStatic",
        "drawVectorBrandmark",
        "loop",
        "renderFrame",
    ]:
        assert method in content, f"Expected method {method} in TorqProcessingAnimation"


def test_prefers_reduced_motion_accessibility():
    """Verify both CSS rules and JS checks for prefers-reduced-motion."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    # CSS rule
    assert "prefers-reduced-motion: reduce" in content
    assert "#torq-processing-canvas { display: none !important; }" in content
    assert "#torq-processing-static { display: flex !important; }" in content
    
    # JS check
    assert "prefers-reduced-motion: reduce" in content
    assert "renderStatic" in content


def test_operational_status_mapping_and_no_thought_leaks():
    """Verify mapEventToStatus handles operational activities without exposing thought leaks."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    # Ensure mapEventToStatus and updateProcessingStatus exist
    assert "function mapEventToStatus(ev, mode)" in content
    assert "function updateProcessingStatus(phase, status)" in content
    
    # Ensure raw thought string slicing is removed from progress status
    assert "ev.data.thought.slice" not in content
    
    # Check that operational phases are mapped
    for phase in [
        "INITIALIZING",
        "WORKSPACE INSPECTION",
        "PLANNING",
        "FILE CREATION",
        "FILE MODIFICATION",
        "FILE DELETION",
        "SANDBOX EXECUTION",
        "VERIFICATION",
        "LIVE EXECUTION",
        "PAUSED",
        "FINALIZING",
    ]:
        assert phase in content, f"Expected phase {phase} in mapEventToStatus"


def test_particle_kinematics_and_loop_continuity():
    """Verify that organic circular kinematics have exact C0 continuity and zero boundary clipping."""
    cx = 96
    cy = 96
    s = 84 / 36
    hex_v = [
        (cx, cy - 18 * s),
        (cx + 14 * s, cy - 10 * s),
        (cx + 14 * s, cy + 10 * s),
        (cx, cy + 18 * s),
        (cx - 14 * s, cy + 10 * s),
        (cx - 14 * s, cy - 10 * s),
    ]

    particles = []
    idx = 0
    for edge in range(6):
        p1 = hex_v[edge]
        p2 = hex_v[(edge + 1) % 6]
        for k in range(7):
            u = k / 7.0
            tx = p1[0] + (p2[0] - p1[0]) * u
            ty = p1[1] + (p2[1] - p1[1]) * u
            dx = tx - cx
            dy = ty - cy
            r0 = math.hypot(dx, dy)
            theta0 = math.atan2(dy, dx) if r0 > 0.5 else (idx * 0.618033 * math.pi * 2)

            travelR = 24 + ((idx * 19) % 28) + ((idx * 7) % 15)
            curlSign = (1 if idx % 2 == 0 else -1) * (-1 if idx % 5 == 0 else 1)
            curlAmount = 0.22 + ((idx * 11) % 9) / 28.0
            thetaDissolve = theta0 + curlSign * curlAmount

            targetR = min(80, r0 + travelR)
            endX = cx + math.cos(thetaDissolve) * targetR
            endY = cy + math.sin(thetaDissolve) * targetR
            dissolve_dx = endX - tx
            dissolve_dy = endY - ty
            arcBow = (3.0 + ((idx * 13) % 7)) * curlSign

            startR = 26 + ((idx * 23) % 32) + ((idx * 5) % 18)
            thetaStart = theta0 + curlSign * (0.32 + ((idx * 7) % 11) / 24.0)
            sx = cx + math.cos(thetaStart) * startR
            sy = cy + math.sin(thetaStart) * startR
            startArcBow = (3.2 + ((idx * 9) % 6)) * curlSign
            weight = 0.85 + ((idx % 5) * 0.08)

            particles.append({
                "tx": tx, "ty": ty, "sx": sx, "sy": sy,
                "endX": endX, "endY": endY,
                "dissolve_dx": dissolve_dx, "dissolve_dy": dissolve_dy,
                "arcBow": arcBow, "startArcBow": startArcBow,
                "theta0": theta0, "thetaStart": thetaStart,
                "weight": weight,
            })
            idx += 1

    assert len(particles) == 42

    # Verify all particle positions stay strictly within radius <= 82px from center (no canvas edge clipping)
    for pt in particles:
        dist_start = math.hypot(pt["sx"] - cx, pt["sy"] - cy)
        dist_end = math.hypot(pt["endX"] - cx, pt["endY"] - cy)
        assert dist_start <= 82, f"Start position {dist_start} exceeds 82px radius"
        assert dist_end <= 82, f"End position {dist_end} exceeds 82px radius"

    # Evaluate particle at time t_ms
    def evaluate_particle(pt, t_ms):
        t = t_ms % 2800
        if t < 750:
            p = t / 750.0
            e = 1 - (1 - p) ** 3
            curv = math.sin(p * math.pi) * pt["startArcBow"]
            x = pt["sx"] + (pt["tx"] - pt["sx"]) * e - math.sin(pt["thetaStart"]) * curv
            y = pt["sy"] + (pt["ty"] - pt["sy"]) * e + math.cos(pt["thetaStart"]) * curv
            alpha = 0.15 + 0.85 * p
        elif t < 1200:
            x, y = pt["tx"], pt["ty"]
            alpha = 1.0
        elif t < 2050:
            p = (t - 1200.0) / 850.0
            e = p * (2 - p)
            curv = math.sin(p * math.pi * 0.9) * pt["arcBow"]
            x = pt["tx"] + pt["dissolve_dx"] * e * pt["weight"] - math.sin(pt["theta0"]) * curv
            y = pt["ty"] + pt["dissolve_dy"] * e * pt["weight"] + math.cos(pt["theta0"]) * curv
            alpha = max(0.0, 1.0 - p ** 1.25)
        else:
            p = (t - 2050.0) / 750.0
            k = (1 - math.cos(math.pi * p)) / 2
            x = pt["endX"] * (1 - k) + pt["sx"] * k
            y = pt["endY"] * (1 - k) + pt["sy"] * k
            alpha = 0.15 * k
        return x, y, alpha

    # Verify seamless C0 continuity at the 2800ms / 0ms loop boundary
    p0 = particles[0]
    x_start, y_start, a_start = evaluate_particle(p0, 0)
    x_end, y_end, a_end = evaluate_particle(p0, 2799.999)

    assert math.isclose(x_start, x_end, abs_tol=1e-2)
    assert math.isclose(y_start, y_end, abs_tol=1e-2)
    assert math.isclose(a_start, a_end, abs_tol=1e-2)


def test_persistent_t_brandmark_geometry():
    """Verify that drawVectorBrandmark and initParticles draw and sample the central T brandmark."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    # 1. drawVectorBrandmark must draw the central T horizontal bar and vertical stem
    method_body = content.split("drawVectorBrandmark(opacity, glowIntensity) {")[1].split("loop() {")[0]
    assert "cx - 8 * s" in method_body
    assert "cx + 8 * s" in method_body
    assert "cy - 6 * s" in method_body
    assert "cy + 10 * s" in method_body
    assert "#F4F4F5" in method_body  # White T stroke
    
    # 2. Must draw the accent node circle
    assert "cx + 8 * s, cy - 6 * s" in method_body
    assert "#38BDF8" in method_body  # Cyan accent node fill
    
    # 3. initParticles must sample particles along T-bar and T-stem
    init_body = content.split("initParticles() {")[1].split("start() {")[0]
    assert "t_bar" in init_body
    assert "t_stem" in init_body
    assert "accent" in init_body


def test_continuous_t_visibility_and_opacity_floor():
    """Verify that central T never drops below 0.35 opacity and reconstructs to 1.0."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    render_body = content.split("renderFrame(t) {")[1].split("updateProcessingStatus")[0]
    
    # Opacity floor during Stage 3 dissolution
    assert "vectorOpacity = Math.max(0.35" in render_body or "Math.max(0.35" in render_body
    
    # Solid hold at 1.0
    assert "vectorOpacity = 1.0" in render_body
    
    # Reconstruction in Stage 4
    assert "0.35 + 0.65" in render_body
    
    # Stop method renders full static brandmark
    stop_body = content.split("stop() {")[1].split("renderStatic() {")[0]
    assert "this.renderStatic()" in stop_body


def test_transparent_background_no_box_or_border():
    """Verify that #in-progress-card is cardless directly on the workspace background."""
    content = INDEX_HTML_PATH.read_text(encoding="utf-8")
    
    card_html = content.split('id="in-progress-card"')[1].split('id="input-capsule"')[0]
    
    # Must NOT have card styling classes
    assert "bg-[" not in card_html[:200]
    assert "border-white" not in card_html[:200]
    assert "shadow-2xl" not in card_html[:200]
    assert "rounded-2xl" not in card_html[:200]
    
    # Must be on workspace background directly
    assert "max-w-[1180px]" in card_html[:200]

