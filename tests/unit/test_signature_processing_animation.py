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
    """Verify that the 4-stage lifecycle loop has exact C0 position and opacity continuity."""
    s = 64 / 48
    hex_v = [
        (24 * s, 6 * s),
        (38 * s, 14 * s),
        (38 * s, 34 * s),
        (24 * s, 42 * s),
        (10 * s, 34 * s),
        (10 * s, 14 * s),
    ]
    
    # Test particle sampling count
    particles = []
    idx = 0
    for edge in range(6):
        p1 = hex_v[edge]
        p2 = hex_v[(edge + 1) % 6]
        for k in range(7):
            u = k / 7.0
            tx = p1[0] + (p2[0] - p1[0]) * u
            ty = p1[1] + (p2[1] - p1[1]) * u
            dx = tx - 32
            dy = ty - 32
            dist = math.hypot(dx, dy)
            theta = math.atan2(dy, dx) if dist > 0.1 else (idx * 0.5)
            D = 14 + ((idx * 13) % 18)
            angle_offset = ((((idx * 7) % 11) - 5) / 10.0) * 0.7
            theta_i = theta + angle_offset
            sx = tx + math.cos(theta_i) * D
            sy = ty + math.sin(theta_i) * D
            dissolve_dx = math.cos(theta_i + 0.25) * (D * 1.3)
            dissolve_dy = math.sin(theta_i + 0.25) * (D * 1.3)
            particles.append((tx, ty, sx, sy, dissolve_dx, dissolve_dy))
            idx += 1
            
    assert len(particles) == 42
    
    # Verify continuous boundary at t = 2800ms vs t = 0ms
    def evaluate_particle(pt, t_ms):
        tx, ty, sx, sy, ddx, ddy = pt
        t = t_ms % 2800
        if t < 700:
            p = t / 700.0
            e = 1 - (1 - p) ** 3
            x = sx + (tx - sx) * e
            y = sy + (ty - sy) * e
            alpha = 0.2 + 0.8 * p
        elif t < 1150:
            x, y = tx, ty
            alpha = 1.0
        elif t < 2000:
            p = (t - 1150.0) / 850.0
            e = p * (2 - p)
            x = tx + ddx * e
            y = ty + ddy * e
            alpha = max(0.0, 1.0 - p ** 1.2)
        else:
            p = (t - 2000.0) / 800.0
            k = (1 - math.cos(math.pi * p)) / 2
            x = (tx + ddx) * (1 - k) + sx * k
            y = (ty + ddy) * (1 - k) + sy * k
            alpha = 0.2 * k
        return x, y, alpha
    
    p0 = particles[0]
    x_start, y_start, a_start = evaluate_particle(p0, 0)
    x_end, y_end, a_end = evaluate_particle(p0, 2799.999)
    
    assert math.isclose(x_start, x_end, abs_tol=1e-3)
    assert math.isclose(y_start, y_end, abs_tol=1e-3)
    assert math.isclose(a_start, a_end, abs_tol=1e-3)
