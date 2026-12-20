# A3 single-request performance

## Eight-rank expert handoff

Each run starts a new engine with cached binaries, loads DeepSeek-V4-Flash
0731 W8A8 and generates 64 greedy tokens from the same 128-token prompt.
The context limit is 256. The KERNEL path warms native decode, runs native
prefill eagerly, then captures and replays the PyPTO TMR decode graph with
DSpark K7. The measurements cover one request per engine.

| Path | Runs | TTFT (ms) | Token 1 to 2 (ms) | Full TPOT (ms/token) | Steady TPOT (ms/token) | Request (s) | Start to last token (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native vLLM Ascend, earlier run series | 3 | 286.09 | 215.73 | 41.76 | 38.98 | 2.91 | — |
| vLLM + KERNEL/TMR, convert at handoff | 2 | 327.54 | 1647.60 | 34.40 | 8.94 | 2.495 | 152.48 |
| vLLM + KERNEL/TMR, device staging | 2 | 345.62 | 778.06 | 20.71 | 9.05 | 1.650 | 162.03 |
| vLLM + KERNEL/TMR, host staging | 2 | 367.99 | 894.47 | 22.43 | 8.92 | 1.781 | 344.86 |
| Pure Serving PROGRAM/TMR, earlier run series | 1 | 2052.55 | — | 18.22 | 13.73 | 3.201 | 649.24 |

Each cell reports the median over that row's runs. TTFT and request time start
at submission to the ready engine. Full TPOT divides the first-to-last token
arrival interval by 63. Steady TPOT uses arrivals 6 through 64 and divides by
58. Start-to-last includes weight loading and engine initialization.

The following pairs were measured on the same eight devices on the staging
prototypes based on `fc9f57b2`. Each run matched all 64 native token IDs.
Each rank captured once, replayed ten times and recorded zero eager fused
submissions. The allocator used `expandable_segments:False` at handoff and
`expandable_segments:True` for the two startup modes. The comparison includes
this allocator change.

| Configuration | Full TPOT, runs 1 / 2 (ms/token) | Cold startup, runs 1 / 2 (s) | Request, runs 1 / 2 (s) |
| --- | --- | --- | --- |
| Convert at handoff | 35.03 / 33.77 | 148.65 / 151.32 | 2.521 / 2.469 |
| Device staging | 20.91 / 20.51 | 141.53 / 179.23 | 1.662 / 1.639 |
| Host staging | 19.54 / 25.33 | 289.41 / 396.75 | 1.600 / 1.963 |

Device staging reduced the median expert handoff stage from 1098 to 4.4 ms.
Host staging produced the fastest individual request in this series and the
largest cold-start cost. Its slowest-rank graph recording took 262 and
695 ms in the two runs. Pure Serving had the lowest full TPOT in the table.

## Earlier TMR and HBG comparison

These measurements used a second A3 machine, eight logical devices and the
same checkpoint, prompt length, output length and greedy sampling. Each entry
is the median of two cold processes. This series predates the startup staging
changes. Both KERNEL paths used decode capture.

| Path | TTFT (ms) | Full TPOT (ms/token) | Steady TPOT (ms/token) | Request (s) | Start to return (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native vLLM Ascend | 344.94 | 40.85 | 38.20 | 2.919 | 98.75 |
| vLLM + KERNEL/TMR | 450.42 | 73.79 | 15.91 | 5.099 | 104.11 |
| vLLM + KERNEL/HBG | 411.32 | 96.10 | 23.51 | 6.466 | 104.01 |
| Pure Serving PROGRAM/TMR | 1704.47 | 17.37 | 13.11 | 2.799 | 490.18 |
| Pure Serving PROGRAM/HBG | 2882.23 | 42.88 | 23.85 | 5.584 | 483.95 |

## Sixteen-rank and service measurements

An earlier single-host KERNEL/TMR capture experiment held decode TP4 and
K7 fixed. The two eight-rank requests took 6.96 and 5.69 s, with full
TPOT of 84.46 and 84.50 ms/token. The two sixteen-rank requests took 8.25
and 6.69 s, with full TPOT of 104.08 and 100.19 ms/token. These samples
cover the earlier rank-count experiment. Startup expert staging has only
been validated at eight ranks.

In a separate single-node HTTP workload, each engine completed 20 requests
at concurrency one, with 1024 input and 128 output tokens, and zero errors.
Native vLLM Ascend delivered 26.30 output tokens/s and 798.40 ms mean TTFT.
Pure Serving delivered 4.40 output tokens/s and 2240.08 ms mean TTFT. The
engines ran on different hosts and software stacks. Two-host disaggregated
prefill/decode has no validated end-to-end performance result in this series.
