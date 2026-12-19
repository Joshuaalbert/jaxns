"""Independent schedule control. Run this script in a fresh Python process."""

import argparse
import csv
import dataclasses
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
from jax.experimental import io_callback

from benchmarks.issue_317.study import posterior_error, problem
from jaxns.constrained_sampler import ReflectionSampler
from jaxns.core import NestedSampler
from jaxns.sampling.reflection import ReflectionTuning, _finish_window


def run(name: str, start: int, count: int, output: Path) -> None:
    model, reference = problem(name)
    runner = NestedSampler(
        model=model, root_allocation_degree=150, allocation_target="uniform",
        collect_phantom_samples=False, initial_capacity=13500,
        sampler=ReflectionSampler(num_cycles=18, adapt_velocity=True),
    )
    schedule = []
    recording = True

    def transfer(generation, h, speed):
        index = int(generation) - 1
        if recording:
            assert index == len(schedule)
            schedule.append((np.asarray(h), np.asarray(speed)))
        # A longer replay holds the pilot's last setting, without consulting
        # any movement seen in the replay. A shorter one uses only the prefix.
        return schedule[min(index, len(schedule) - 1)]

    def finish(tuning: ReflectionTuning) -> ReflectionTuning:
        updated = _finish_window(tuning)
        s = updated.settings
        h, speed = io_callback(
            transfer, (s.step_size, s.velocity_scale), s.generation,
            s.step_size, s.velocity_scale, ordered=True,
        )
        return dataclasses.replace(
            updated, settings=dataclasses.replace(s, step_size=h, velocity_scale=speed)
        )

    # Limit instrumentation to the benchmark process. The runner, random
    # keys, proposal distribution and batch boundaries stay unchanged.
    with patch("jaxns.sampling.reflection._finish_window", finish), output.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "problem", "seed", "arm", "error", "uncert", "moment_error", "calls", "updates", "h"
        ])
        for seed in range(start, start + count):
            schedule.clear()
            for arm, key in (("pilot", seed + 1000000), ("replay", seed)):
                recording = arm == "pilot"
                state = runner.run(jax.random.PRNGKey(key))
                jax.effects_barrier()
                if bool(state.needs_growth) or int(state.termination_reason):
                    raise RuntimeError(f"Unexpected early stop for {name} {seed} {arm}")
                result = state.to_result()
                n = int(result.total_num_samples)
                settings = state.reflection_tuning.settings
                if recording:
                    assert len(schedule) == int(settings.generation) > 0
                h, velocity = schedule[min(len(schedule), int(settings.generation)) - 1]
                np.testing.assert_array_equal(settings.step_size, h)
                np.testing.assert_array_equal(settings.velocity_scale, velocity)
                writer.writerow([
                    name, key, arm, float(result.log_Z_mean) - reference,
                    float(result.log_Z_uncert), posterior_error(name, result, n),
                    int(result.total_num_likelihood_evaluations),
                    int(settings.generation), float(settings.step_size),
                ])
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", choices=["ridge", "rosen", "curve", "jones", "css", "spike"])
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    run(options.problem, options.start, options.count, options.output)
