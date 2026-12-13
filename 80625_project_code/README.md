These are all the python scripts used for the Causal Machine Learning class project: How Confident Can a Bounded Causal Learner Be?

- sim.py : This is where the core environment is created. Creates all DAGs, computes local likelihoods and the exact posterior, the bounded update, the claims, the expected-entropy estimate for information greedy design, and the DODO reimplementation.
- run.py : This script runs the experiments. Draws environments, runs the four designs across all R-bounds and the three claims, runs DODO after every cycle, saves results
- analyze.py : Turns the experiment data into the figures (design, rate, DODO, calibration) and the numbers quoted in the paper
