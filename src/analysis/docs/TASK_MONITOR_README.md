# Task Monitor and Automation Script

## Overview

The `monitor_and_complete_tasks.py` script automatically monitors running optimization processes and completes all follow-up tasks. This allows you to start it and leave it running unattended for ~10 hours.

## What It Does

1. **Monitors Processes**: Watches for completion of:
   - S4 validation (20-seed run)
   - S3 weight optimizer
   - S3 threshold sweep
   - S3 feature evaluation

2. **Waits for Completion**: Checks every 5 minutes (configurable) for up to 10 hours

3. **Automatically Completes Follow-ups**:
   - Reviews S4 validation results
   - Checks S3 optimizer results
   - Runs S3 validation if PR-AUC > 0.50
   - Generates summary report

## Usage

### Quick Start (Recommended)

```bash
# Windows
analysis\utils\run_task_monitor.bat

# Or directly:
py -3 analysis\utils\monitor_and_complete_tasks.py
```

### Advanced Options

```bash
py -3 analysis\utils\monitor_and_complete_tasks.py \
    --max-wait-hours 10.0 \      # Max hours to wait (default: 10.0)
    --check-interval 300 \        # Check every N seconds (default: 300 = 5 min)
    --skip-wait \                 # Skip waiting, do follow-ups immediately
    --quick \                     # Use quick mode for validation
    --verbose                     # Verbose logging
```

### Check Status Anytime

To see current progress without waiting:

```bash
py -3 analysis\check_task_status.py
```

This shows:
- Which processes are running
- Latest results from completed tasks
- What's left to do

## Output Files

All results are saved to:

- **S4 Validation**: `results/analysis/S4_validation/validation_summary.json`
- **S3 Optimization**: `results/analysis/S3_weight_optimization/summary.json`
- **S3 Validation** (if run): `results/analysis/S3_validation/validation_summary.json`
- **Summary Report**: `results/analysis/task_completion_report.md` (temporary, see `Project-Chronicle/parameters_tunings/OPTIMIZATION_STATUS_2025_11_13.md` for consolidated status)
- **Log File**: `logs/task_monitor.log`

## Example Workflow

1. **Start the monitor** (before leaving):
   ```bash
   py -3 analysis\utils\monitor_and_complete_tasks.py
   ```

2. **Check status anytime** (from another terminal):
   ```bash
   py -3 analysis\utils\check_task_status.py
   ```

3. **After completion**, check the consolidated status:
   - Temporary report: `results\analysis\task_completion_report.md`
   - Consolidated status: `Project-Chronicle\parameters_tunings\OPTIMIZATION_STATUS_2025_11_13.md`

4. **Review results** and proceed with:
   - Updating `config.py` with best weights
   - Updating documentation
   - Exporting results for manuscript

## Notes

- The script checks for running processes by looking for Python processes and checking script file modification times (Windows) or process command lines (Unix)
- If a process appears to have stopped, the script waits a bit longer to ensure files are written
- All errors are logged to `logs/task_monitor.log`
- The script is safe to interrupt (Ctrl+C) - it will complete tasks up to that point

## Troubleshooting

**Q: Script says processes are running but they're not?**
- On Windows, process detection uses file modification times as a heuristic
- Wait a few minutes and check again, or use `--skip-wait` to proceed

**Q: Validation didn't run even though PR-AUC > 0.50?**
- Check the log file for errors
- Manually run: `py -3 analysis\optimization\s3_validate_optimized_weights.py --seeds 20`

**Q: Want to skip waiting and just do follow-ups?**
- Use `--skip-wait` flag: `py -3 analysis\utils\monitor_and_complete_tasks.py --skip-wait`

