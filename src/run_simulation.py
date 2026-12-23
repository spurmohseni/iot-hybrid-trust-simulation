#!/usr/bin/env python
"""Run a single trust simulation scenario.

This script runs a single scenario (S1, S2, S3, S5, S6) with configurable parameters.
"""

import argparse
import sys
import json
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import SimulationConfig
from simulation_scenarios.horizontal_only import HorizontalOnlySimulation
from simulation_scenarios.vertical_only import VerticalOnlySimulation
from simulation_scenarios.joint_trust import JointTrustSimulation
from simulation_scenarios.locality_recovery import LocalitySimulation, RecoverySimulation


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def run_scenario(scenario: str, config: SimulationConfig, seed: int = 42, 
                 quick: bool = False, output_dir: Path = None):
    """Run a single scenario."""
    
    scenario = scenario.upper()
    
    if scenario == "S1":
        sim = HorizontalOnlySimulation(config, seed=seed)
    elif scenario == "S2":
        sim = VerticalOnlySimulation(config, seed=seed)
    elif scenario == "S3":
        sim = JointTrustSimulation(config, seed=seed)
    elif scenario == "S5":
        sim = LocalitySimulation(config, seed=seed)
    elif scenario == "S6":
        sim = RecoverySimulation(config, seed=seed)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    
    if quick:
        config.num_devices = 50
        config.num_time_steps = 20
    
    success = sim.run_simulation()
    
    if not success:
        raise RuntimeError(f"Scenario {scenario} simulation failed")
    
    results = sim.results
    
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / f"{scenario.lower()}_seed-{seed}_results.json"
        with open(out_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Results written to {out_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run a single trust simulation scenario")
    parser.add_argument("--scenario", type=str, required=True, 
                        choices=["S1", "S2", "S3", "S5", "S6", "s1", "s2", "s3", "s5", "s6"],
                        help="Scenario to run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--profile", type=str, default="balanced", 
                        help="Deployment profile (conservative, balanced, aggressive)")
    parser.add_argument("--preset", type=str, default=None, help="Deployment preset")
    parser.add_argument("--mode", type=str, default="full", 
                        choices=["full", "quick", "ultra_quick", "realistic"],
                        help="Simulation mode")
    parser.add_argument("--quick", action="store_true", help="Run in quick mode (50 devices, 20 steps)")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    config = SimulationConfig(
        deployment_profile=args.profile,
        preset=args.preset,
        optimization_mode=args.mode if not args.quick else "quick"
    )
    
    output_dir = Path(args.output) if args.output else None
    
    try:
        results = run_scenario(args.scenario, config, args.seed, args.quick, output_dir)
        print(f"Scenario {args.scenario.upper()} completed successfully")
        if isinstance(results, dict) and 'summary' in results:
            print(f"Summary: {results['summary']}")
    except Exception as e:
        logging.error(f"Scenario failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()