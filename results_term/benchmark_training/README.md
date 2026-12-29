# benchmark_training
What this is: A speed and memory test of training on a 6 GB laptop GPU.
Open first: benchmark.json
What it shows: With 32 ECGs per step and 2 loader processes, one pass over the training data takes about 9 seconds and 118 MB of GPU memory.
Files:
- benchmark.json: time and memory for each setting tried.
- run_config.json: the command and code version.
