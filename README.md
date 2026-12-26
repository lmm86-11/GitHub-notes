# Risk-matched solar climb selection

Code and reference results for *Risk-Matched Evaluation of Outcome-Based Segment Selection for Solar-Powered Fixed-Wing Climb*. The study compares a learned outcome selector with fixed, uniformly resampled, and forecast-conditioned scenario rankers in paired flight simulations.

Each controller evaluates the same maneuver menu. Evaluation covers effective segment yield, battery and corridor events, desktop decision latency, and rolling mission completion. The policies are calibrated on separate cases, and pooled risk equivalence is assessed on held-out proposals. Archived-wind replay uses observed horizontal winds within the simulator.

## Quick start

The pinned environment was checked with 64-bit CPython 3.8.5 on Windows. In an environment using Python 3.8, run these commands from the repository root.

    python -m pip install -r requirements.txt
    python -B experiments/expand_climb.py --smoke

The smoke check verifies nested scenario rollouts against the original implementation and checks abstention handling. It runs on synthetic samples and needs no checkpoint or network data.



