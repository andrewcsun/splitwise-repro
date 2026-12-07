"""Background NVML sampler for GPU power, SM utilization, memory and SM clock.

Reading these counters needs no root. Setting power caps does (see set_power_limit).
We deliberately avoid torch.cuda in the parent process: vLLM spawns its own worker
and a CUDA context here would waste memory and complicate process start-up.
"""
import os
import subprocess
import threading
import time

try:
    import pynvml
except ImportError:  # laptop / dry-run
    pynvml = None


def _nvml_index():
    """Map the GPU vLLM will use (first visible CUDA device) to an NVML index."""
    if "NVML_DEVICE_INDEX" in os.environ:
        return int(os.environ["NVML_DEVICE_INDEX"])
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if cvd.isdigit():
        return int(cvd)
    if cvd and pynvml is not None:  # a UUID such as GPU-xxxx or MIG-xxxx
        for i in range(pynvml.nvmlDeviceGetCount()):
            uuid = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(i))
            uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
            if uuid == cvd:
                return i
    return 0


class PowerSampler:
    def __init__(self, interval_s=0.05):
        self.interval = interval_s
        self.samples = []  # (t, power_W, sm_util_pct, mem_used_GB, sm_clock_MHz)
        self._stop = threading.Event()
        self._thread = None
        self.ok = False
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(_nvml_index())
            self.ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[power] NVML unavailable: {e}")

    def _loop(self):
        while not self._stop.is_set():
            t = time.perf_counter()
            try:
                p = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                u = pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu
                m = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / 1e9
                c = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)
                self.samples.append((t, p, u, m, c))
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.interval)

    def start(self):
        self.samples = []
        if self.ok:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        return self.summary()

    def summary(self, skip_s=0.5):
        """Means over the window, skipping the first skip_s seconds (ramp-up)."""
        if not self.samples:
            return dict(power_mean_W=None, power_max_W=None, sm_util_mean=None,
                        mem_used_GB=None, sm_clock_mean_MHz=None, n_samples=0)
        t0 = self.samples[0][0]
        s = [x for x in self.samples if x[0] - t0 >= skip_s] or self.samples
        n = len(s)
        return dict(
            power_mean_W=sum(x[1] for x in s) / n,
            power_max_W=max(x[1] for x in s),
            sm_util_mean=sum(x[2] for x in s) / n,
            mem_used_GB=max(x[3] for x in s),
            sm_clock_mean_MHz=sum(x[4] for x in s) / n,
            n_samples=n,
        )

    # ---- power limits -------------------------------------------------------
    def limits(self):
        """(current_W, default_W, min_W, max_W) or None."""
        if not self.ok:
            return None
        try:
            cur = pynvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000
            dflt = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(self.handle) / 1000
            lo, hi = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(self.handle)
            return cur, dflt, lo / 1000, hi / 1000
        except Exception:  # noqa: BLE001
            return None

    def set_power_limit(self, watts):
        """Try NVML (works as root), then passwordless `sudo -n nvidia-smi -pl`.
        Returns True on success. Never prompts for a password."""
        try:
            pynvml.nvmlDeviceSetPowerManagementLimit(self.handle, int(watts * 1000))
            return True
        except Exception:  # noqa: BLE001
            pass
        idx = str(_nvml_index())
        try:
            r = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", idx, "-pl", str(int(watts))],
                               capture_output=True, text=True, timeout=30)
            return r.returncode == 0
        except Exception:  # noqa: BLE001
            return False
