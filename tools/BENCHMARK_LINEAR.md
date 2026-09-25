# Linear convolution benchmark

`bench_linear` measures callback-time distribution for synthetic linear models. It intentionally reports callback
times rather than only throughput: a convolution implementation can have a low average cost and still cause audio
dropouts when periodic work exceeds the callback deadline.

Build and run a Release benchmark with:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target bench_linear -j
build-release/tools/bench_linear
```

The optional arguments are `taps`, `callback size`, `seconds`, `fft|direct`, and `cold|verify`. The `cold` mode
touches a 64 MiB buffer before each timed callback to expose cache-sensitive plans. `verify` renders an impulse
through the entire requested filter—including a one-minute filter—and compares every output sample with its tap.

## Dispatch tuning

The FFT path partitions uniformly. The first partition's worth of taps is convolved directly, which keeps the latency
at zero, and every partition behind it is the same size, so every transform is the same size and none of them is ever
the large one. Partitions after the first multiply the spectra of blocks that have already arrived, so that work is
spread across the callbacks that run no transform: only the forward transform, the first partition's multiplies and
the inverse transform land in the callback where a block completes.

| Taps | Implementation | Direct head | Partition |
|---:|---|---:|---:|
| up to 1,024 | direct | | |
| up to 2,048 | FFT | 256 | 256 |
| up to 8,192 | FFT | 512 | 512 |
| more | FFT | 1,024 | 1,024 |

The table was chosen on the 99th-percentile callback rather than the mean, with
[NAMBench](https://github.com/rikkus/NAMBench)'s `nam_ir_benchmark` on an Apple M2 and a Raspberry Pi 500 (Cortex-A76)
at 16- to 256-sample callbacks:

- Direct convolution through 1,024 taps, as before. Forced to FFT, the uniform plan has the lower mean from 513 taps,
  but at 16- and 32-sample callbacks its transform callback costs more than direct convolution's flat profile until
  well past 1,024 taps.
- A 256-tap partition up to 2,048 taps and 512 up to 8,192 keep the transform callback short while leaving few enough
  partitions that their spread multiplies stay cheap.

These are `bench_linear` results, FFT forced, 32-sample callbacks, 10 seconds each, on a Raspberry Pi 500 pinned to one
core at 2.4 GHz, with the previous tiered plan for comparison:

| Taps | Tiered mean (us) | Tiered p99 (us) | Tiered max (us) | Uniform mean (us) | Uniform p99 (us) | Uniform max (us) | Overruns (tiered / uniform) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4.78 | 17.65 | 17.93 | 2.71 | 10.13 | 10.22 | 0 / 0 |
| 2,048 | 6.95 | 30.02 | 30.30 | 3.00 | 10.20 | 10.28 | 0 / 0 |
| 4,096 | 9.12 | 52.76 | 53.17 | 4.18 | 22.02 | 22.33 | 0 / 0 |
| 8,192 | 11.43 | 111.41 | 114.19 | 4.74 | 22.04 | 22.54 | 0 / 0 |
| 48,000 | 16.60 | 111.35 | 209.89 | 9.15 | 44.69 | 45.20 | 0 / 0 |
| 240,000 | 22.53 | 220.07 | 554.24 | 26.82 | 47.11 | 50.69 | 0 / 0 |
| 1,200,000 | 41.25 | 250.02 | 1,901.67 | 117.46 | 148.00 | 170.20 | 29 / 0 |
| 2,880,000 | 73.98 | 285.28 | 4,451.88 | 266.15 | 319.87 | 360.22 | 29 / 0 |

Up to a second of impulse response the uniform plan is cheaper on average and in its worst callback. Beyond that its
worst callback stays bounded, where the tiered plan's largest transforms overran the deadline, but its mean grows with
the number of partitions: 2.8 times the tiered plan's at 1,200,000 taps and 3.6 times at 2,880,000. Multi-second
filters would want larger partitions behind the first ones, with the same spreading.

On Apple silicon, run `bench_linear` with nothing else busy: it does not ask for a high-priority thread, so macOS may
schedule it on an efficiency core, which roughly doubles every figure in a run.

These numbers are hardware-specific. When changing the FFT backend, data layout, or dispatch table, rerun warm and
cold-cache tests on every supported architecture and optimize for the worst callback distribution, not only mean CPU.
