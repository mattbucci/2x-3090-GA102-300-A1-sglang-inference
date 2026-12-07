# PCIe link health through the x8/x8 riser (issue #48, 2026-12-06)

**Question.** The R9700 rig's second card logs thousands of bad packets a second on one lane of its riser link and has dropped off the bus six times (their issue 63). This rig has the same board, BIOS and riser adapter. Does it happen here?

**Answer: no.**

- The link on root port `00:01.3` (GPU 1) logged 727 receiver errors and 82 bad packets in 20 days, all corrected, none in the card-to-host direction. Under a SWE-bench lane that is one receiver error about every 8 minutes at 16 GT/s; the R9700's link passes through Recovery 30,000 to several million times more often. No replay timeout, no replay rollover and no card loss (no Xid 79 in the journal back to May).
- The weak lanes are the same as on the R9700 rig: all 33 lane errors are on lanes 3 and 4 of that link (R9700: lane 3).
- The link on root port `00:01.1` (GPU 0) has no error at all, but it is not healthy on this boot: it trained at 8 GT/s instead of 16 GT/s, and 32 of 90 idle-to-busy speed changes needed two to four attempts. The three earlier boots in the journal trained both links at 16 GT/s. A reboot retrains it.
- The kernel sees none of this: the root ports have no AER capability. The NVIDIA driver counts at the card's end (`nvidia-smi pci -gErrCnt`).

## The rig

| | |
|---|---|
| Board, BIOS, CPU | MSI MPG B650I EDGE WIFI (MS-7D73), BIOS 1.33 of 2023-05-12, Ryzen 9 7900 |
| Riser | JMT ADT-F36B-F37B-D8S: the x16 slot split x8/x8, PCIe 4.0, MCIO cables, no retimer. Cable routing was not recorded (needs a look at the machine). |
| Cards | 2x RTX 3090 Founders Edition, vBIOS 94.02.4B.00.0B on both, joined by an NVLink bridge (4 links) |
| Software | kernel 6.18.0-zen1-1-zen-p2p, NVIDIA open module 595.71.05, booted 2026-11-15 22:57 after a hard reset (the previous boot's journal ends mid-run at 22:45) |
| Branch 1 | root port `00:01.1` to GPU 0 `01:00.0` |
| Branch 2 | root port `00:01.3` to GPU 1 `03:00.0` |

GPU-to-GPU traffic rides the NVLink bridge (38.4 GiB/s measured), so the riser links carry host traffic only: 43 MB/s to each card and 17 MB/s back during decode. On the R9700 rig every all-reduce crosses the riser.

## Per link

| | Branch 1 (`00:01.1`, GPU 0) | Branch 2 (`00:01.3`, GPU 1) |
|---|---|---|
| Link under load | 8 GT/s x8 on this boot | 16 GT/s x8 |
| Equalization | 8 GT/s: completed with every phase unsuccessful. 16 GT/s: never done | all phases successful at 8 and 16 GT/s |
| Root port AER | none | none |
| Status flags before the first clear (20 days) | none | card: receiver error, bad TLP, lane errors and parity mismatch on lanes 3 and 4. Root port: correctable error, parity mismatch on all 8 lanes |
| Driver counters since boot | all zero | 727 receiver errors, 82 bad TLPs (82 NAKs sent), 3 LCRC errors, 4 sync header errors. Zero bad DLLPs, NAKs received, replays, rollovers |
| Lane errors since boot, lanes 0 to 7 | 0 0 0 0 0 0 0 0 | 0 0 0 **21 12** 0 0 0 |
| SWE-bench lane, 61 min logged, 39 min at full speed | no flag | 5 receiver errors, 2 of them with a bad TLP |
| Idle, 60 s without and 60 s with a server | no flag (link parked at 2.5 GT/s) | no flag (parked) |
| Copies at the link's ceiling, 2 min per direction | 6.03 GiB/s in, 5.96 out, no flag, no count | 11.65 GiB/s in, 11.55 out (about 1,400 GiB each way), no flag, no count |
| Wake test, 90 one-token requests 40 s apart | 90 answered, no flag. 32 wake-ups needed 2 to 4 attempts | 90 answered, no flag. Every wake-up one attempt, 0.235 ms (max 0.244) |
| Decode from cold, 10.6 min, 54,000 tokens, cards 35/42 to 58/70 °C | no flag, no count | no flag, no count |
| Kernel `aer_dev_correctable` | all zero (the kernel cannot see the link) | all zero |

"Flag" is a status bit found set by `scripts/pcie_link_errors.py`; "count" is a driver counter read through NVML.

## What the errors are

- **One direction, two lanes.** Receiver errors, bad TLPs and lane errors are logged by the receiving end, here the card: host to card. The card never received a NAK and never replayed a packet, so the other direction is clean.
- **Mostly errors outside packets.** A receiver error means the card's physical layer lost its framing; the link then passes through Recovery, which takes well under a millisecond. The card logged 727 of those against 82 bad TLPs, each answered with a NAK and sent again. Only 3 of the 82 had a bad LCRC, a bit error inside the packet itself.
- **Within the specification.** One error in 8 minutes on eight lanes at 16 GT/s is a bit error ratio near 2e-14; the limit is 1e-12, which would be one error every 8 seconds. The links never enter L1 (L1 entry count zero, the cards' own ASPM setting reads disabled), so the time at 16 GT/s is time in L0.
- **Not steady.** 5 errors in 39 minutes at full speed during the SWE lane, then none in the 53 minutes at full speed that followed (copies, wake test, decode). Five events do not show what drives the rate. The loggers now record the card temperature with every count.
- **Load does not provoke them.** Saturating the link changes what a bit error turns into, not how many there are: 2,800 GiB over branch 2 produced no error.
- **Root-port parity flags are not lane errors.** Each of the 5 receiver errors came with a parity mismatch on 3 to 6 of the root port's 8 lanes in the same 2-second row. None of the speed changes left one. The R9700 rig reads these bursts as the trace of a pass through Recovery; here they mark only the Recovery that follows a receiver error at the card.

## Overnight under load (added 2026-12-07)

Loggers ran through three more SWE-bench cells, 20:54 to 07:58: 11.1 hours logged, 6.9 hours with the links at full speed (`overnight-swe-lane.json`).

| | Branch 1 (GPU 0, 8 GT/s) | Branch 2 (GPU 1, 16 GT/s) |
|---|---|---|
| Receiver errors | 0 | 16, one every 26 minutes at full speed |
| Bad TLPs | 0 | 2 |
| Lane errors, NAKs received, replays, rollovers | 0 | 0 |
| Changes up, slow ones | 73, 16 slow (longest 99 ms) | 73, none slow |

| Card temperature (GPU 1) | Hours at 16 GT/s | Receiver errors |
|---|---|---|
| under 55 °C | 0.65 | 1 |
| 55 to 64 °C | 2.07 | 1 |
| 65 to 69 °C | 1.84 | 2 |
| 70 to 74 °C | 2.37 | 12 |

- **Errors lean to the hot end, the opposite of the R9700 rig.** 12 of 16 came at 70 °C or more, in a third of the time (binomial p = 0.001). Six of those fell within nine minutes (22:09 to 22:18); counted as one event the lean is weaker (p = 0.04). One night does not settle it.
- The overall rate, 2.3 an hour, is a bit error ratio near 8e-15.
- Every receiver error added exactly one to the driver's L0-to-Recovery count and left a multi-lane parity burst at the root port (16 of 16).

## Speed changes

The NVIDIA driver parks an idle card's link at 2.5 GT/s (through 5 GT/s) and raises it when the card gets work. A one-token request holds the link up for about 17 seconds.

| Wake test, 90 changes up per link | Branch 1 (to 8 GT/s) | Branch 2 (to 16 GT/s) |
|---|---|---|
| First attempt succeeded | 58 | 90 |
| Needed 2 / 3 / 4 attempts | 23 / 5 / 4 | none |
| Training time, median (longest) | 0.21 ms (74 ms) | 0.235 ms (0.244 ms) |
| Driver's L0-to-Recovery count for the hour | 320 | 270 (3 per wake-up: one up, two down) |
| Request latency, median | 87 ms with a retry, 84 ms without | |

- A failed attempt on branch 1 sits in training at 8 GT/s for 24 ms, falls back to 2.5 GT/s and tries again. About one attempt in three fails, independent of the attempt before.
- The driver's "link speed switch error" count stays at 0, so the driver does not see the retries. Its Recovery counter does: after 20 days GPU 0 has about 900 more Recovery entries than a retry-free link with the same number of wake-ups (taking GPU 1 as that link and one Recovery per receiver error).
- Nothing but work wakes a link: exactly 90 changes up for 90 requests on each link, with NVML read every second by the logger and every 4 seconds by the fan service.

## Trained speed per boot

| Boot | `00:01.1` (GPU 0) | `00:01.3` (GPU 1) |
|---|---|---|
| 2026-06-15 11:24 | 16 GT/s x8 | 16 GT/s x8 |
| 2026-06-15 18:29 | 16 GT/s x8 | 16 GT/s x8 |
| 2026-10-22 22:01 | 16 GT/s x8 | 16 GT/s x8 |
| 2026-11-15 22:57 (current, after a hard reset) | **8 GT/s x8** | 16 GT/s x8 |

From the kernel's `available PCIe bandwidth` line (`boot-trained-speed.txt`). The speed is set in firmware before any driver loads and holds until the next boot. `scripts/pcie_nvml_counters.py check` flags it. Cost while serving: none measurable, because the links carry tens of MB/s. Bulk copies to GPU 0 run at 6.0 instead of 11.6 GiB/s.

## Holding the links at full speed (the R9700 rig pins its links)

- **The driver's "prefer maximum performance" power mode does not do it.** Set through NVML on both cards, read back as set, and nothing changed: the idle cards stayed in P8 at 210 MHz, about 40 W, and the links parked at 2.5 GT/s as before (`power-mode-*.json`, `window2.log`). The mode was put back to adaptive.
- **Untried:** the driver's registry key `RMPcieLinkSpeed` has a "lock at load" bit. It is staged in `systemd/modprobe-nvidia-pcie-link-lock.conf`, not installed; it needs a boot, and only a boot shows whether GA102 honours it.
- A pin would lock branch 1 at the 8 GT/s it has on this boot. It would also keep branch 2 at 16 GT/s around the clock, which is where its errors are.

## Not done

- Lane margining (`pcilmr`): would give an eye margin per lane for lanes 3 and 4. A link that drops during it stays down until a reboot.
- A reboot, to retrain branch 1 and to compare both branches at 16 GT/s.
- A BIOS newer than 1.33, and the AER option of the AMD setup menu if this board has one, so the kernel can log link errors.

## Files

| File | Content |
|---|---|
| `summary.json` | every number above, built by the summary script from the raw logs |
| `lspci-link-fields-before-first-clear.txt` | link fields of the four devices before any status bit was cleared |
| `boot-trained-speed.txt` | kernel boot lines with the trained speed, four boots |
| `driver-counters-rm.json` | the driver's full counter set at 19:55, read with `scripts/pcie_rm_counters.py` |
| `swe-lane-watch-flag-and-link-change-rows.json`, `rate-swe-lane-60s.json` | the SWE lane before the gap: rows with a flag or a link change |
| `rate-idle-noserver.json`, `rate-idle-server.json`, `rate-decode.json` | flag counts at idle and during the decode run |
| `stress-1.json`, `stress-2.json` | `scripts/bench/pcie_link_stress.py`, two runs of two passes. In run 1 the GPU-to-GPU rows carry no `path`: they ran over NVLink too. `training` under a root port counts polls that caught it mid-retrain; it is not an error. |
| `wake-requests.json`, `wake-speed-full-rate.txt`, `wake-speed-log-200us.json` | the wake test: requests, the root ports polled 252,000 times a second, and every slow training with its last eight link states |
| `decode-load.json` | the decode run's requests |
| `power-mode-*.json` | idle and busy arms and 60 s of root-port polling in "prefer maximum performance", and 30 s after the return to adaptive |
| `overnight-swe-lane.json` | the overnight lane: every error with card temperature, time at full speed per temperature band |
| `window.log`, `window2.log` | the two scripts' own logs |
| `run/` | the scripts as they ran: the two gap scripts, the request generators, the power-mode helper and the summary script (paths point at the host's work directory) |

The raw logger output (flag rows every 2 s, driver counters every second) stays on the host under `/var/tmp/pcie-48/`.

Tools: `scripts/pcie_link_errors.py` (root; `scan`, `rate`, `watch`, `speed`), `scripts/pcie_nvml_counters.py` (driver counters; `check`, `watch`), `scripts/pcie_rm_counters.py` (the counters NVML leaves out), `scripts/bench/pcie_link_stress.py`, `scripts/install_link_loggers.sh` (boot-time units, not installed).
