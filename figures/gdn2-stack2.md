# GDN2 Ascend chunk training A2 measurements

`f57982c9` → `f663cfe4`, with the previous PR on the same main revision at `a49eaaff`.

Seven-shape geometric mean of **1.174× forward** and **1.490× forward + backward**. The synchronized previous PR comparison is **1.316×** for training. The intermediate revision `14257825` isolates BK64 and the VK fix from the K32 state change.

![A2 measurements](gdn2-a2-stack2.png)

[Raw samples, profiles and validation](gdn2-stack2-measurements.json) · [Timing harness](gdn2-a2-bench.py)

Ascend 910B3 on CANN 9.1.0 and Triton-Ascend 3.6.0. Device 7, NUMA 2 cores 72–79. Each source runs in a separate process. Each version has 20 synchronized samples per dense workload and 420 per packed control. Timing includes dispatch and allocation and excludes compilation. The K256 masked VK state case has no compilable upstream baseline and is excluded from speedup calculations.
