"""
demo_telemetry.py — CLI demo that runs a simulated MALE UAV mission
and prints live engine telemetry to the console.

Usage:
    python scripts/demo_telemetry.py
    python scripts/demo_telemetry.py --fault bearing_degradation --severity 0.6
    python scripts/demo_telemetry.py --seed 42 --hz 2
"""

from __future__ import annotations

import argparse
import sys
import os
import time

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.simulator.engine_model import PistonEngine, EngineConfig, FaultType
from backend.simulator.uav_model import UAVModel
from backend.simulator.mission import MissionProfile, MissionPhase
from backend.simulator.sensors import SensorSimulator
from backend.simulator.fault_manager import FaultManager


# --- ANSI colors for terminal output ------------------------------------------

class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def health_color(health: float) -> str:
    if health >= 80:
        return Colors.GREEN
    elif health >= 50:
        return Colors.YELLOW
    else:
        return Colors.RED


def format_header() -> str:
    return (
        f"\n{Colors.BOLD}{Colors.CYAN}"
        f"{'='*80}\n"
        f"  AEROTWIN AI -- PISTON ENGINE TELEMETRY DEMO\n"
        f"  Physics-informed simulation | Rotax 912-class reference\n"
        f"{'='*80}{Colors.RESET}\n"
    )


def format_telemetry(t: float, mission: dict, uav: dict, engine: dict, fault: dict) -> str:
    """Format a single telemetry frame for console output."""
    h_color = health_color(engine.get("health", 100))
    fault_str = fault.get("fault_type", "NONE")
    fault_color = Colors.RED if fault_str != "NONE" else Colors.GREEN

    lines = [
        f"\n{Colors.DIM}{'─'*80}{Colors.RESET}",
        f"  {Colors.BOLD}T = {t:7.1f}s{Colors.RESET}    "
        f"Phase: {Colors.CYAN}{mission.get('phase', '?'):15s}{Colors.RESET}  "
        f"Progress: {mission.get('phase_progress', 0)*100:5.1f}%  "
        f"Elapsed: {mission.get('total_elapsed', 0):7.1f}s / {mission.get('total_duration', 0):.0f}s",
        "",
        f"  {Colors.BOLD}UAV{Colors.RESET}",
        f"    Alt: {uav.get('altitude', 0):7.1f} m    "
        f"IAS: {uav.get('airspeed', 0):5.1f} m/s    "
        f"VS: {uav.get('vertical_speed', 0):+6.2f} m/s    "
        f"Throttle: {uav.get('throttle', 0):5.1f}%",
        f"    Pitch: {uav.get('pitch', 0):+5.1f}°    "
        f"Roll: {uav.get('roll', 0):+5.1f}°    "
        f"Yaw: {uav.get('yaw', 0):5.1f}°    "
        f"OAT: {uav.get('ambient_temperature', 15):+5.1f}°C",
        "",
        f"  {Colors.BOLD}ENGINE{Colors.RESET}",
        f"    RPM: {engine.get('rpm', 0):7.1f}    "
        f"Load: {engine.get('engine_load', 0):5.1f}%    "
        f"Fuel: {engine.get('fuel_flow', 0):5.1f} L/hr    "
        f"Vib: {engine.get('vibration', 0):5.2f} mm/s",
        f"    CHT: {engine.get('cht', 0):6.1f}°C    "
        f"EGT: {engine.get('egt', 0):6.1f}°C    "
        f"Oil P: {engine.get('oil_pressure', 0):4.2f} bar    "
        f"Oil T: {engine.get('oil_temperature', 0):5.1f}°C",
        "",
        f"  {Colors.BOLD}HEALTH{Colors.RESET}",
        f"    {h_color}Health: {engine.get('health', 100):5.1f}%{Colors.RESET}    "
        f"Degradation: {engine.get('degradation_index', 0)*100:5.2f}%    "
        f"Hours: {engine.get('operating_hours', 0):.4f}    "
        f"Fault: {fault_color}{fault_str}{Colors.RESET}",
    ]

    if fault.get("is_active"):
        lines.append(
            f"    {Colors.RED}[!] FAULT ACTIVE -- "
            f"Severity: {fault.get('current_severity', 0)*100:.1f}% "
            f"(target: {fault.get('target_severity', 0)*100:.0f}%){Colors.RESET}"
        )

    return "\n".join(lines)


def parse_fault_type(s: str) -> FaultType:
    """Parse fault type from CLI argument."""
    mapping = {
        "overheating": FaultType.OVERHEATING,
        "oil_pressure_loss": FaultType.OIL_PRESSURE_LOSS,
        "misfire": FaultType.MISFIRE,
        "bearing_degradation": FaultType.BEARING_DEGRADATION,
        "none": FaultType.NONE,
    }
    key = s.lower().strip()
    if key not in mapping:
        raise ValueError(
            f"Unknown fault type: '{s}'. "
            f"Options: {', '.join(mapping.keys())}"
        )
    return mapping[key]


def main():
    parser = argparse.ArgumentParser(description="AeroTwin AI — Engine Telemetry Demo")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--hz", type=float, default=1.0, help="Display update rate (Hz)")
    parser.add_argument("--sim-hz", type=float, default=10.0, help="Internal simulation rate (Hz)")
    parser.add_argument("--fault", type=str, default=None, help="Fault to inject mid-mission")
    parser.add_argument("--severity", type=float, default=0.5, help="Fault severity (0–1)")
    parser.add_argument("--fault-onset", type=float, default=30.0, help="Fault onset duration (s)")
    parser.add_argument(
        "--fault-at", type=float, default=0.4,
        help="Inject fault at this fraction of mission progress (0–1)"
    )
    parser.add_argument("--fast", action="store_true", help="Run as fast as possible (no sleep)")
    args = parser.parse_args()

    # ── Initialize components ────────────────────────────────────────────
    mission = MissionProfile(seed=args.seed)
    uav = UAVModel(seed=args.seed + 1)
    engine = PistonEngine()
    engine.seed(args.seed + 2)
    sensors = SensorSimulator(seed=args.seed + 3)
    fault_mgr = FaultManager()

    fault_type = parse_fault_type(args.fault) if args.fault else None
    fault_injected = False

    dt_sim = 1.0 / args.sim_hz
    dt_display = 1.0 / args.hz
    sim_steps_per_display = max(1, int(dt_display / dt_sim))

    print(format_header())
    print(f"  Seed: {args.seed}  |  Sim: {args.sim_hz} Hz  |  Display: {args.hz} Hz")
    print(f"  Mission duration: ~{mission.total_duration:.0f}s")
    if fault_type:
        print(f"  Fault: {fault_type.value} at severity {args.severity}")
        print(f"  Fault injection at: {args.fault_at*100:.0f}% mission progress")
    print()

    # Start engine
    engine.start()

    sim_time = 0.0
    display_counter = 0

    try:
        while not mission.is_complete:
            # Run simulation sub-steps
            for _ in range(sim_steps_per_display):
                if mission.is_complete:
                    break

                # Update mission
                phase = mission.update(dt_sim)

                # Get throttle from mission profile
                throttle = mission.get_target_throttle()

                # Update UAV
                uav.update(phase, throttle, dt_sim)

                # Check fault injection timing
                if (fault_type and not fault_injected
                        and mission.total_elapsed / mission.total_duration >= args.fault_at):
                    fault_mgr.inject_fault(fault_type, args.severity, args.fault_onset)
                    fault_injected = True
                    print(f"\n  {Colors.RED}{Colors.BOLD}>>> FAULT INJECTED: "
                          f"{fault_type.value} at severity {args.severity} <<<{Colors.RESET}")

                # Update fault effects
                effects = fault_mgr.update(dt_sim)
                engine.apply_fault_effects(effects)

                # Update engine
                engine.update(
                    throttle_pct=throttle,
                    altitude_m=uav.state.altitude,
                    ambient_temp_c=uav.state.ambient_temperature,
                    dt=dt_sim,
                )

                sim_time += dt_sim

            # Get clean values
            uav_clean = uav.get_state_dict()
            engine_clean = engine.get_state_dict()

            # Apply sensor noise
            uav_noisy = sensors.apply_dict(uav_clean, dt_display)
            engine_noisy = sensors.apply_dict(engine_clean, dt_display)

            # Display
            telemetry = format_telemetry(
                t=sim_time,
                mission=mission.get_status_dict(),
                uav=uav_noisy,
                engine=engine_noisy,
                fault=fault_mgr.get_status_dict(),
            )
            print(telemetry)

            if not args.fast:
                time.sleep(dt_display)

            display_counter += 1

    except KeyboardInterrupt:
        print(f"\n\n  {Colors.YELLOW}Simulation interrupted.{Colors.RESET}")

    # Summary
    engine.stop()
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*80}")
    print(f"  MISSION COMPLETE")
    print(f"{'='*80}{Colors.RESET}")
    print(f"  Total sim time:    {sim_time:.1f}s")
    print(f"  Display frames:    {display_counter}")
    print(f"  Operating hours:   {engine.state.operating_hours:.4f}")
    print(f"  Final health:      {engine.state.health:.1f}%")
    print(f"  Final degradation: {engine.state.degradation_index*100:.2f}%")
    if fault_injected:
        print(f"  Fault injected:    {fault_type.value}")
        print(f"  Final severity:    {fault_mgr.current_severity*100:.1f}%")
    print()


if __name__ == "__main__":
    main()
