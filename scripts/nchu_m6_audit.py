"""Check a prepared protocol against the actual network/environment; no traffic learning."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from nchu_demand import load_counts
from nchu_env import GateEnv, Signal
from nchu_m4_data import atomic_json, environment_options, verify, verify_runtime
from nchu_protocol import protocol
from nchu_research_metrics import ResearchMetrics, reward_from_components
from nchu_scenario import network
from nchu_signal_plan import SignalPlan, STEP


def audit(root):
    root = Path(root)
    contract = verify(root)
    runtime = verify_runtime(root, contract)
    conf = contract["config"]
    frozen = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if frozen != protocol(conf):
        raise ValueError("Frozen protocol does not describe this configuration")
    if conf["device"] == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("Frozen CUDA device is unavailable")
    scenarios = {}
    for name in contract["scenarios"]:
        counts, options = environment_options(root, name)
        env = GateEnv(counts, **options)
        try:
            if (env.observation_space.shape != (65,) or env.action_space.n != 2
                    or env.horizon != conf["horizon_s"] or STEP != conf["simulation_step_s"]):
                raise ValueError("Actual environment does not match frozen observation/action/timing contract")
            plan = SignalPlan.load(options["pedestrian_plan"])
            if plan.document["basis"] != "synthetic":
                raise ValueError("This protocol accepts synthetic plans only")
            bins = load_counts(counts)
            totals = {mode: sum(n for bucket in bins.values() for (_, _, m), n in bucket.items() if m == mode)
                      for mode in ("car", "motorcycle", "pedestrian")}
            scenarios[name] = {"demand_totals": totals, "horizon_s": env.horizon,
                               "observation_size": env.observation_space.shape[0], "actions": int(env.action_space.n)}
        finally:
            env.close()
    with TemporaryDirectory(prefix="nchu-m6-audit-") as temporary:
        folder = Path(temporary)
        network(folder)
        net = ET.parse(folder / "gate.net.xml")
        signal = Signal(net)
        if signal.arms != [set("EW"), set("NS")] or signal.durations != [20, 5, 3, 2] * 2:
            raise ValueError("Generated signal program differs from frozen rules")
        # Exercise the real nominal controller without starting SUMO or SB3.
        for elapsed, action, should_switch in ((9, 1, False), (10, 1, True), (44, 0, False), (45, 0, True)):
            signal.phase, signal.elapsed = 0, elapsed
            if signal.advance(action, False) != should_switch:
                raise ValueError("Nominal minimum/maximum green differs from protocol")
        if net.findall("connection[@from='P_in'][@to='S_out']") or any(c.get("tl") for c in net.findall("connection[@from='P_in']")):
            raise ValueError("Parking permission/signal differs from protocol")
        capacity = ResearchMetrics(net, ET.Element("routes")).capacity
    # An independently specified example documents the one-unit weights.
    if reward_from_components(conf["reward_profile"], {"vehicle_stopped_s": 10,
            "departure_delay_s": 3, "pedestrian_wait_s": 5, "actual_switches": 99, "legacy_queue_s": 999}) != -18:
        raise ValueError("Reward weights differ from frozen protocol")
    report = {"milestone": "M6", "status": "passed", "contract_sha256": contract["contract_sha256"],
              "validation_kind": "static contract and generated-network audit, not traffic training or safety certification",
              "runtime": runtime, "budget": frozen["budget"], "scenarios": scenarios,
              "queue_reference_by_arm": capacity, "formal_training_started": any((root / "models").glob("*/state.json")),
              "next_step": "M7: separate quality-gated pilots, then DQN/PPO training in resumable <=60 minute batches"}
    atomic_json(root / "readiness.json", report)
    return report
