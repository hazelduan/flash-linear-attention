"""Time chunk_gdn2 on four separate source trees on one Ascend device.

Source CANN, set ASCEND_RT_VISIBLE_DEVICES to one idle device and pin the parent
to CPUs local to it. Use FLA_CI_ENV=0 FLA_CACHE_MODE=disabled, with no launch
blocking, fake capacity or backend overrides. Place main, prev, release and extra
checkouts (or symlinks) beside this file. Execute python gdn2-a2-bench.py.
The first tree is upstream, the second the previous PR merged with that same
upstream, the third includes BK64 and the VK repair, and the fourth also uses full K32
state slabs. Each process imports one tree.
Only one process runs work at a time. All synchronized samples are retained.
"""

import sys
from pathlib import Path

if "--worker" in sys.argv:
    sys.path.insert(0, str(Path.cwd()))
    import gc
    import importlib.metadata
    import json
    import os
    import statistics
    import sys
    import time
    from pathlib import Path

    import torch
    import torch_npu
    from tbe.common.platform import set_current_compile_soc_info

    torch.npu.set_device(0)
    set_current_compile_soc_info(torch.npu.get_device_name(0))
    import fla
    from benchmarks.ops.registry import generate_inputs, get_op
    from fla.ops.gdn2 import chunk_gdn2
    from fla.utils.ascend_ub_manager import get_ub_manager

    assert get_ub_manager().ub_capacity_bytes == 196608
    config = get_op("chunk_gdn2")
    inputs = None
    do = None

    def stats(values):
        q = statistics.quantiles(values, n=10, method="inclusive")
        return dict(
            median=statistics.median(values),
            mean=statistics.mean(values),
            std=statistics.stdev(values),
            min=min(values),
            p10=q[0],
            p90=q[8],
            samples=values,
        )

    def fn(mode):
        def forward():
            return chunk_gdn2(**inputs, **config.extra_kwargs)[0]

        if mode == "fwd":
            return forward()
        return torch.autograd.grad(forward(), tuple(x for x in inputs.values() if x.requires_grad), do)

    def result(value):
        print("WORKER_RESULT " + json.dumps(value), flush=True)

    result(
        dict(
            status="ready",
            pid=os.getpid(),
            source=fla.__file__,
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            visible_devices=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            torch=torch.__version__,
            torch_npu=torch_npu.__version__,
            triton=importlib.metadata.version("triton-ascend"),
        )
    )
    for line in sys.stdin:
        command = json.loads(line)
        try:
            if command["action"] == "stop":
                break
            if command["action"] == "prepare":
                inputs = None
                do = None
                gc.collect()
                torch.npu.empty_cache()
                torch.manual_seed(42)
                inputs = generate_inputs(config, **command["shape"], dtype=torch.bfloat16, device="npu")
                if command["fp32_gate"]:
                    inputs["g"] = inputs["g"].float().detach().requires_grad_(True)
                if command["packed"]:
                    inputs["cu_seqlens"] = torch.tensor([0, 15, 80, 145], device="npu", dtype=torch.int64)
                do = torch.randn_like(inputs["v"])
                result(dict(status="prepared"))
                continue
            mode = command["mode"]
            n = command["samples"]
            warmups = command["warmups"]
            for _ in range(warmups):
                fn(mode)
            torch.npu.synchronize()
            raw = []
            for _ in range(n):
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                torch.npu.synchronize()
                begin = time.perf_counter()
                start.record()
                fn(mode)
                end.record()
                torch.npu.synchronize()
                finish = time.perf_counter()
                raw.append(
                    dict(begin=begin, end=finish, wall_ms=(finish - begin) * 1000, event_ms=start.elapsed_time(end))
                )
            accepted = raw
            value = dict(
                status="passed",
                mode=mode,
                warmups=warmups,
                wall_ms=stats([x["wall_ms"] for x in accepted]),
                event_ms=stats([x["event_ms"] for x in accepted]),
                raw_samples=raw,
                quality=dict(accepted=n, excluded=len(raw) - n),
            )
            gc.collect()
            torch.npu.empty_cache()
            result(value)
        except BaseException as error:
            result(dict(status="failed", error=repr(error)))
            raise

    sys.exit(0)

import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
(root / "results").mkdir(exist_ok=True)
out = root / "results/quad-interleaved.json"
record = dict(
    status="starting",
    quality_policy="All synchronized samples retained without latency filtering.",
    physical_device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
    cpu_affinity=sorted(os.sched_getaffinity(0)),
    rows=[],
)
workers = {}
logs = {}


def save():
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(out)


def receive(variant):
    process = workers[variant]
    while True:
        line = process.stdout.readline()
        assert line, f"{variant} worker exited {process.poll()}"
        logs[variant].write(line)
        logs[variant].flush()
        if line.startswith("WORKER_RESULT "):
            value = json.loads(line[len("WORKER_RESULT ") :])
            assert value["status"] != "failed", value
            return value


def send(variant, command):
    process = workers[variant]
    process.stdin.write(json.dumps(command) + "\n")
    process.stdin.flush()
    return receive(variant)


save()
try:
    for variant in ("main", "prev", "release", "extra"):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root / variant) + ":" + env.get("PYTHONPATH", "")
        logs[variant] = (root / "results" / f"quad-{variant}.log").open("w")
        errors = (root / "results" / f"quad-{variant}.stderr").open("w")
        workers[variant] = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            cwd=root / variant,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            bufsize=1,
        )
    for variant in workers:
        record.setdefault("workers", {})[variant] = receive(variant)
        assert Path(record["workers"][variant]["source"]).resolve().is_relative_to((root / variant).resolve())
        save()
    shapes = [
        (1, 8192, 96, 128),
        (2, 16384, 16, 128),
        (4, 2048, 16, 128),
        (4, 4096, 64, 128),
        (8, 2048, 32, 256),
        (8, 1024, 8, 64),
        (1, 32768, 1, 32),
    ]
    cases = [("production_B1_T2048_H16_D128", dict(B=1, T=2048, H=16, D=128), True, False)]
    cases += [(f"B{B}_T{T}_H{H}_D{D}", dict(B=B, T=T, H=H, D=D), False, False) for B, T, H, D in shapes]
    cases += [(f"packed_T145_D{D}", dict(B=1, T=145, H=2, D=D), True, True) for D in (32, 128)]
    for packed_only in (False, True):
        record["status"] = "packed-confirmation" if packed_only else "primary-matrix"
        save()
        store = {
            (variant, i): dict(
                results=[],
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                visible_devices=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                warmups="3 for the seven dense rows, 20 for short/production controls",
                samples=200 if packed_only else 10,
                protocol="per-case ABCD/DCBA,3 warmups on primary dense rows, 20 on controls; warm cache released between source batches",
            )
            for variant in workers
            for i in (0, 1)
        }
        for name, shape, fp32_gate, packed in cases:
            if packed_only and not packed:
                continue
            for variant in workers:
                send(variant, dict(action="prepare", shape=shape, fp32_gate=fp32_gate, packed=packed))
            for mode in ("fwd", "fwdbwd"):
                for i, order in enumerate((("main", "prev", "release", "extra"), ("extra", "release", "prev", "main"))):
                    for variant in order:
                        row = send(
                            variant,
                            dict(
                                action="measure",
                                mode=mode,
                                samples=200 if packed_only else 10,
                                warmups=3 if name.startswith("B") else 20,
                            ),
                        )
                        row.update(
                            case=name, **shape, gate_dtype="torch.float32" if fp32_gate else "torch.bfloat16"
                        )
                        store[variant, i]["results"].append(row)
                        prefix = "packed" if packed_only else "matrix"
                        path = root / "results" / f"quad-{prefix}-{variant}-r{i}.json"
                        path.write_text(json.dumps(store[variant, i], indent=2) + "\n")
                        record["rows"].append(
                            dict(
                                case=name,
                                mode=mode,
                                variant=variant,
                                round=i,
                                packed=packed_only,
                                median=row["wall_ms"]["median"],
                                excluded=row["quality"]["excluded"],
                            )
                        )
                        save()
    record["status"] = "complete"
except BaseException as error:
    record.update(status="failed", error=repr(error))
    raise
finally:
    for variant, worker in workers.items():
        if worker.poll() is None:
            try:
                worker.stdin.write(json.dumps(dict(action="stop")) + "\n")
                worker.stdin.flush()
                worker.wait(timeout=30)
            except BaseException:
                worker.terminate()
    save()
