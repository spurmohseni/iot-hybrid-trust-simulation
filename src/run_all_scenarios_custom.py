#!/usr/bin/env python
"""Run all simulation scenarios in batch mode.

This script runs multiple scenarios with multiple seeds for statistical robustness.
"""

import argparse
import sys
import json
import logging
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import SimulationConfig
from simulation_scenarios.horizontal_only import HorizontalOnlySimulation
from simulation_scenarios.vertical_only import VerticalOnlySimulation
from simulation_scenarios.joint_trust import JointTrustSimulation
from simulation_scenarios.locality_recovery import LocalitySimulation, RecoverySimulation


@dataclass
class ScenarioResult:
    scenario: str
    seed: int
    success: bool
    results: Dict[str, Any] = None
    error: str = None
    duration: float = 0.0


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


SCENARIO_CLASSES = {
    "S1": HorizontalOnlySimulation,
    "S2": VerticalOnlySimulation,
    "S3": JointTrustSimulation,
    "S5": lambda config, seed: LocalitySimulation(config, seed=seed, mode="locality"),
    "S6": lambda config, seed: RecoverySimulation(config, seed=seed, mode="recovery"),
}


def run_single_scenario(scenario: str, seed: int, config_dict: dict, output_dir: Path) -> ScenarioResult:
    """Run a single scenario with a specific seed."""
    start_time = time.time()
    
    try:
        # Recreate config from dict
        config = SimulationConfig(
            deployment_profile=config_dict.get('deployment_profile', 'balanced'),
            preset=config_dict.get('preset'),
            optimization_mode=config_dict.get('optimization_mode'),
            manuscript_filter=config_dict.get('manuscript_filter')
        )
        
        # Get scenario class
        scenario_cls = SCENARIO_CLASSES.get(scenario.upper())
        if not scenario_cls:
            raise ValueError(f"Unknown scenario: {scenario}")
        
        # Run simulation
        sim = scenario_cls(config, seed=seed)
        results = sim.run()
        
        # Save results
        out_file = output_dir / f"{scenario.lower()}_seed-{seed}_results.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        duration = time.time() - start_time
        return ScenarioResult(
            scenario=scenario.upper(),
            seed=seed,
            success=True,
            results={'output_file': str(out_file)},
            duration=duration
        )
        
    except Exception as e:
        duration = time.time() - start_time
        return ScenarioResult(
            scenario=scenario.upper(),
            seed=seed,
            success=False,
            error=str(e),
            duration=duration
        )


def main():
    parser = argparse.ArgumentParser(description="Run all trust simulation scenarios in batch")
    parser.add_argument("--profile", type=str, default="balanced", 
                        help="Deployment profile (conservative, balanced, aggressive)")
    parser.add_argument("--preset", type=str, default=None, help="Deployment preset")
    parser.add_argument("--scenarios", type=str, default="S1,S2,S3,S5,S6", 
                        help="Comma-separated list of scenarios")
    parser.add_argument("--seeds-per-scenario", type=int, default=10, 
                        help="Number of seeds per scenario")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--mode", type=str, default="full", 
                        choices=["full", "quick", "ultra_quick", "realistic"],
                        help="Simulation mode")
    parser.add_argument("--version-tag", type=str, required=True, 
                        help="Version tag for this batch run")
    parser.add_argument("--manuscript-filter", type=str, default=None, 
                        help="Manuscript filter (e.g., m3)")
    parser.add_argument("--output-base", type=str, default="data/results", 
                        help="Base output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    # Parse scenarios
    scenarios = [s.strip().upper() for s in args.scenarios.split(",")]
    
    # Create base config
    config = SimulationConfig(
        deployment_profile=args.profile,
        preset=args.preset,
        optimization_mode=args.mode,
        manuscript_filter=args.manuscript_filter
    )
    
    config_dict = config.to_dict()
    config_dict.update({
        'deployment_profile': args.profile,
        'preset': args.preset,
        'optimization_mode': args.mode,
        'manuscript_filter': args.manuscript_filter,
    })
    
    # Prepare output directory
    output_base = Path(args.output_base) / args.version_tag
    output_base.mkdir(parents=True, exist_ok=True)
    
    # Generate seed list
    seeds = list(range(1, args.seeds_per_scenario + 1))
    
    # Prepare tasks
    tasks = []
    for scenario in scenarios:
        for seed in seeds:
            scenario_output_dir = output_base / scenario
            tasks.append((scenario, seed, config_dict, scenario_output_dir))
    
    print(f"Running {len(tasks)} tasks ({len(scenarios)} scenarios x {len(seeds)} seeds)")
    print(f"Scenarios: {scenarios}")
    print(f"Seeds per scenario: {args.seeds_per_scenario}")
    print(f"Workers: {args.workers}")
    print(f"Output: {output_base}")
    
    # Run tasks
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_single_scenario, *task): task for task in tasks}
        
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            
            status = "OK" if result.success else "FAILED"
            print(f"[{status}] {result.scenario} seed={result.seed} ({result.duration:.1f}s)")
            if not result.success:
                print(f"  Error: {result.error}")
    
    # Summary
    success_count = sum(1 for r in results if r.success)
    total_count = len(results)
    print(f"\nCompleted: {success_count}/{total_count} successful")
    
    # Save summary
    summary_file = output_base / "batch_summary.json"
    with open(summary_file, 'w') as f:
        json.dump({
            'version_tag': args.version_tag,
            'scenarios': scenarios,
            'seeds_per_scenario': args.seeds_per_scenario,
            'total_tasks': total_count,
            'successful': success_count,
            'failed': total_count - success_count,
            'results': [asdict(r) for r in results]
        }, f, indent=2, default=str)
    
    print(f"Summary written to {summary_file}")
    
    if success_count < total_count:
        sys.exit(1)


if __name__ == "__main__":
    main()