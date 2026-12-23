#!/usr/bin/env python
"""Quick smoke test for all scenarios.

Runs each scenario with minimal configuration to verify basic functionality.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import SimulationConfig
from simulation_scenarios.horizontal_only import HorizontalOnlySimulation
from simulation_scenarios.vertical_only import VerticalOnlySimulation
from simulation_scenarios.joint_trust import JointTrustSimulation
from simulation_scenarios.locality_recovery import LocalitySimulation, RecoverySimulation


def setup_logging():
    """Configure logging."""
    logging.basicConfig(
        level=logging.WARNING,  # Reduce noise
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def run_smoke_test(scenario_name: str, sim_class, config: SimulationConfig, seed: int = 999) -> bool:
    """Run a quick smoke test for a scenario."""
    print(f"\nTesting {scenario_name}...")
    
    try:
        # Use ultra-quick settings
        config.num_devices = 10
        config.num_time_steps = 5
        
        sim = sim_class(config, seed=seed)
        success = sim.run_simulation()
        
        # Basic validation - check if simulation succeeded and has results
        if not success:
            print(f"  FAIL: {scenario_name} - simulation returned False")
            return False
        
        # Check if results dict exists
        if not hasattr(sim, 'results') or not isinstance(sim.results, dict):
            print(f"  FAIL: {scenario_name} - no results dict")
            return False
        
        print(f"  OK: {scenario_name} completed")
        if 'summary' in sim.results:
            print(f"    Summary keys: {list(sim.results['summary'].keys())}")
        return True
        
    except Exception as e:
        print(f"  FAIL: {scenario_name} - {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run smoke tests for all scenarios")
    parser.add_argument("--profile", type=str, default="balanced", help="Deployment profile")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
    else:
        setup_logging()
    
    config = SimulationConfig(
        deployment_profile=args.profile,
        optimization_mode="ultra_quick"
    )
    
    print("=" * 50)
    print("SMOKE TESTS FOR ALL SCENARIOS")
    print("=" * 50)
    
    tests = [
        ("S1 - HorizontalTrust", HorizontalOnlySimulation),
        ("S2 - VerticalTrust", VerticalOnlySimulation),
        ("S3 - JointTrust", JointTrustSimulation),
        ("S5 - Locality", LocalitySimulation),
        ("S6 - Recovery", RecoverySimulation),
    ]
    
    results = []
    for name, sim_class in tests:
        success = run_smoke_test(name, sim_class, config)
        results.append((name, success))
    
    print("\n" + "=" * 50)
    print("SMOKE TEST SUMMARY")
    print("=" * 50)
    
    all_passed = True
    for name, success in results:
        status = "PASS" if success else "FAIL"
        print(f"  {status}: {name}")
        if not success:
            all_passed = False
    
    if all_passed:
        print("\nAll smoke tests PASSED")
        sys.exit(0)
    else:
        print("\nSome smoke tests FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()