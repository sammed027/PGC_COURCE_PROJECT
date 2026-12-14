"""CLI script to execute all five scheduling and OpenVINO benchmark experiments."""

import argparse
from backend.config import DEFAULT_WRR_WEIGHTS
from backend.experiments.runner import ExperimentRunner
from backend.inference.engine import OpenVINOInferenceEngine


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Multi-Model GPU Inference with Fair Scheduling experiments (A-E)."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="AUTO",
        help="OpenVINO target device ('AUTO', 'GPU', or 'CPU'). Default: AUTO (prefers GPU).",
    )
    parser.add_argument(
        "--sustained-requests",
        type=int,
        default=450,
        help="Requests per scheduler for Experiment C (Sustained Load). Default: 450.",
    )
    parser.add_argument(
        "--trial-requests",
        type=int,
        default=1500,
        help="Requests per trial for Experiment D (High Contention). Default: 1500.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of trials per scheduler for Experiment D. Default: 5.",
    )
    args = parser.parse_args()

    print("=== Initializing OpenVINO Inference Engine ===")
    engine = OpenVINOInferenceEngine(preferred_device=args.device, warmup_requests=5)
    report = engine.get_device_report()
    print(f"OpenVINO Version : {report.openvino_version}")
    print(f"Available Devices: {report.available_devices}")
    print(f"Selected Device  : {engine.get_primary_execution_device_label()}")
    print(f"Actual Model Devs: {report.actual_execution_devices}")
    print(f"WRR Weights      : {DEFAULT_WRR_WEIGHTS}")

    runner = ExperimentRunner(engine=engine)

    print("\n[Experiment A] Fairness Stress Test (First 40 decisions)...")
    exp_a_sum, _, _ = runner.run_fairness_stress_test()
    print(exp_a_sum.to_string(index=False))

    print("\n[Experiment B] Realistic Request Arrivals...")
    exp_b_sum, _ = runner.run_realistic_arrivals()
    print(exp_b_sum.to_string(index=False))

    print(f"\n[Experiment C] Sustained Load ({args.sustained_requests} requests/scheduler)...")
    exp_c_sum, _ = runner.run_sustained_load(requests_per_algorithm=args.sustained_requests)
    print(exp_c_sum.to_string(index=False))

    print(
        f"\n[Experiment D] Repeated High-Contention "
        f"({args.trials} trials x {args.trial_requests} requests x 3 schedulers)..."
    )
    exp_d_sum, _ = runner.run_high_contention_trials(
        requests_per_trial=args.trial_requests,
        num_trials=args.trials,
    )
    print(exp_d_sum.to_string(index=False))

    print("\n[Experiment E] Sequential vs Asynchronous (AsyncInferQueue) Benchmark...")
    exp_e_sum, _ = runner.run_seq_async_benchmark()
    print(exp_e_sum.to_string(index=False))

    print("\nAll experiment CSV files saved to: results/")


if __name__ == "__main__":
    main()
