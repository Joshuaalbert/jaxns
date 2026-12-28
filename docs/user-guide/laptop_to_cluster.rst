From a laptop to a cluster
==========================

You can start a JAXNS run on a laptop, pause it, and continue the same experiment
on a changing pool of CPU and GPU workers. The scientific process holds the
full run state and decides what to sample. A coordinator routes its requests
to workers, which perform the likelihood evaluations and constrained sampling.

This tutorial starts the scientific process before any workers exist. It waits
until the first worker joins, then starts sampling. More workers can join later.

For a full multi-node application, follow the
`pulsar timing walkthrough <https://github.com/Joshuaalbert/jaxns/tree/develop/showcase/pulsar>`_.
It combines two GPU workers and a scalar CPU worker, compares the run with
single-device controls and checks predictions on a third observing campaign.

Prepare the environment
-----------------------

Install JAXNS on the laptop, coordinator host, and worker hosts. The cluster
hosts also need the distributed extra:

.. code-block:: bash

   pip install 'jaxns[distributed]'

Use matching Python, JAXNS, JAX, and jaxlib versions, and the same precision
settings on all hosts. On GPU hosts, follow the
`JAX installation instructions <https://docs.jax.dev/en/latest/installation.html>`_
for the accelerator software provided by your cluster. Workers may mix CPU and
GPU devices within one run.

Choose a coordinator host that every worker can reach on TCP port 5555. Run the
scientific Python process on that same host, under the same operating-system
user as the coordinator. Worker nodes initiate their connections to this port,
so the coordinator does not need permission to open inbound connections to
worker nodes. Use a trusted cluster network.

Save these downloadable files in one experiment directory:

* :download:`problem.py <../examples/laptop_to_cluster/problem.py>`
* :download:`laptop.py <../examples/laptop_to_cluster/laptop.py>`
* :download:`cluster.py <../examples/laptop_to_cluster/cluster.py>`
* :download:`coordinator.toml <../examples/laptop_to_cluster/coordinator.toml>`
* :download:`workers.toml <../examples/laptop_to_cluster/workers.toml>`

Run the commands below from that directory. Keep model modules and any data
they read available in the same Python environment on the cluster hosts.

Start on the laptop
-------------------

The example uses a small Gaussian likelihood. Replace ``prior_model`` with
your own model when using the workflow for your experiment.

.. literalinclude:: ../examples/laptop_to_cluster/problem.py
   :language: python
   :caption: problem.py

The allocation settings are shared by the local and distributed runners, so
moving the run changes its execution resources while preserving its scientific
configuration. ``unlimited_samples=True`` lets the sample buffers grow as
needed instead of stopping at a fixed sample limit. The machine holding the
state still needs enough memory for the growing sample collection.
``verbose=True`` prints one progress line per goal iteration, using existing
sample counters, maximum log-likelihood, and elapsed times. Distributed runs
also report registration wait time and task counts. Progress reporting does
not construct results or perform evidence sampling.

.. literalinclude:: ../examples/laptop_to_cluster/laptop.py
   :language: python
   :caption: laptop.py

Start the run:

.. code-block:: bash

   python laptop.py

When you decide to move to the cluster, create a pause file in a second terminal:

.. code-block:: bash

   touch PAUSE

The goal condition checks this file after a complete sampling round. Wait for
``laptop.py`` to return and write ``laptop-state.pkl``. If the accuracy goal was
already reached, that file is already ready to transfer. Save the full
``State`` for continuation. A result object alone contains analysis outputs
but does not retain everything needed to resume sampling.

Automatic checkpoints are also written to ``checkpoints/laptop``. Re-running
``laptop.py`` loads its latest checkpoint automatically. To continue locally,
remove ``PAUSE`` first.

Transfer the paused experiment
------------------------------

Copy the scripts, configuration files, and saved state to the coordinator host.
For example, after creating ``~/jaxns-experiment`` there:

.. code-block:: bash

   scp problem.py laptop.py cluster.py coordinator.toml workers.toml laptop-state.pkl \
       coordinator.example.org:~/jaxns-experiment/

The commands in the remaining steps run on cluster hosts. The pause file is
local to the experiment directory and should be absent when resuming.

Start the coordinator and scientific process
--------------------------------------------

This coordinator configuration starts with no workers:

.. literalinclude:: ../examples/laptop_to_cluster/coordinator.toml
   :language: toml
   :caption: coordinator.toml

On the coordinator host:

.. code-block:: bash

   cd ~/jaxns-experiment
   jaxns-cli --config coordinator.toml config validate
   jaxns-cli --config coordinator.toml up
   jaxns-cli --config coordinator.toml status

The status should initially show an empty worker list. ``up`` starts the
coordinator in the background. Keep this host and its allocation running for
the duration of the experiment.

The cluster script loads the laptop state and uses
``DistributedState.from_state`` to prepare it for distributed continuation.
It asks for a tighter evidence uncertainty than the laptop run:

.. literalinclude:: ../examples/laptop_to_cluster/cluster.py
   :language: python
   :caption: cluster.py

Start this scientific job on the coordinator host, for example in a persistent
terminal session or a scheduler allocation pinned to that host:

.. code-block:: bash

   JAX_PLATFORMS=cpu python cluster.py

The process now waits for workers without a worker-arrival deadline. No model
likelihoods are evaluated in the scientific process. It keeps the experiment
state on the coordinator host's CPU, leaving worker GPUs for sampling.

Add one worker per GPU and one CPU worker
-----------------------------------------

On a compute node with two allocated GPUs, edit ``workers.toml`` to use the
coordinator's reachable hostname and a unique ``node_id``:

.. literalinclude:: ../examples/laptop_to_cluster/workers.toml
   :language: toml
   :caption: workers.toml

There is one worker process for each listed device. Use device indices visible
inside the node's allocation, starting at zero for each platform. Add or remove
GPU entries to match the resources you have allocated. Worker settings are
independent of the scientific allocation target.

* ``batch_size`` limits the number of resident chains on that worker.
* ``likelihood_batch_size`` limits simultaneous model inputs, including
  root evaluations, gradients and exact Hessians. If only one of the two
  sizes is given it sets both limits. Both default to one.

For example, a worker with ``batch_size = 8`` and
``likelihood_batch_size = 4`` can keep eight chains in progress and
evaluate up to four proposals at a time. A wide worker can exchange
completed chains for new ones while unfinished chains keep their keys,
brackets and histories on device. Each exchange takes one round trip.
A competing session or a change of direction context can cause the worker
to finish the remaining chains before switching. Custom samplers without
continuations return complete groups.

The runner submits reservations ahead of demand, bounded by the seed
selection window. It commits deterministic task-ID prefixes. Slow tasks can
delay publication of later results. A lost worker restarts its unfinished
tasks using the same requests. Finished tasks remain replayable until
acknowledged. Use matching protocol versions on all nodes.

On that compute node, in an active interactive allocation:

.. code-block:: bash

   jaxns-cli --config workers.toml config validate
   jaxns-cli --config workers.toml up
   jaxns-cli --config workers.toml status

As soon as a worker registers the model, the waiting scientific process starts
dispatching work. The first tasks include JAX compilation. It does not wait for
every configured worker to become ready. On the coordinator host, inspect the
whole pool with:

.. code-block:: bash

   jaxns-cli --config coordinator.toml status

Repeat the worker setup on additional nodes, with a different ``node_id`` for
each. Keep their allocations alive: ``up`` returns after starting background
processes, so it must not be the last command of a batch job whose exit releases
the node. For a worker batch job, run its supervisor in the foreground instead:

.. code-block:: bash

   python -m jaxns.runtime.node --config workers.toml

Put that command after your scheduler directives, environment activation, and
change into the experiment directory. Use either this foreground command or
``jaxns-cli ... up`` for a given node.

Checkpoint, pause, and resume
-----------------------------

Both scripts enable automatic checkpointing with a 60-second cadence. The
cadence is checked after complete sampling rounds, so a long round can take
longer than 60 seconds before its next checkpoint. A changed final state is
always saved when the goal condition returns true. Checkpoints are published
atomically, and an interrupted process resumes from the latest saved state.
Work after that checkpoint may need to be repeated.

Ctrl-C raises ``KeyboardInterrupt`` after saving the current continuation when
checkpointing is enabled. Local checkpointed runs return control after at most
32 replacement batches, with each batch finishing its constrained chains. A
currently compiling or executing batch must finish before its state can be
saved. This bound counts batches, not seconds. No signal callbacks run inside
the compiled sampling loop.

Distributed interruption saves committed samples and the exact pending
requests, then cancels that session's remote work. Its busy workers are fenced
and replaced by their supervisors. Other sessions remain registered, and the
shared coordinator stays running. The next invocation replays saved pending
requests. With checkpointing disabled, Ctrl-C propagates without a save, while
distributed session cleanup still runs.

A Ctrl-C checkpoint can contain an unfinished depth. Resume it through the
same runner before making a local/distributed handoff. Use the ``PAUSE`` file
when you want a completed goal boundary ready to transfer between topologies.

On the cluster, ``touch PAUSE`` requests a clean pause in the same way as on the
laptop. After the script returns, remove the file and run ``cluster.py`` again
to continue. Its ``checkpoints/cluster`` directory takes precedence over the
original laptop state. Keep ``laptop-state.pkl`` and the shared configuration
alongside the script for subsequent invocations. Preserve separate local and
distributed checkpoint directories.

Worker processes may join or leave while the scientific process is running.
If all workers disappear, it retains its state and waits for capacity to return.
If the coordinator itself must be restarted, stop the worker nodes, restart the
coordinator and nodes, then rerun ``cluster.py`` to load the saved continuation.
Automatic sample-buffer growth is also enabled on the cluster, so you do not
need to choose a final sample count in advance.

Measure where the time goes
---------------------------

For models with expensive branches in ``jax.lax.cond``, start with
``likelihood_batch_size = 1``. This keeps the likelihood scalar so only the selected
branch executes. Larger batches can make both branches run under ``vmap``.
Workers keep each constrained chain and its retries on the same device.
Only root likelihoods and whole constrained draws cross the network.
The runner groups large submissions into messages of at most 1,024 roots
or 512 constrained draws so routing headers stay small. These transport
limits leave the number of roots and the worker batch size unchanged.

Take two coordinator ``status`` snapshots around a warmed run on a dedicated
pool. Subtract the counters from the same worker and lease generation.
Use matching revisions of the client, coordinator and node processes. Large
status responses carry the worker list in a separate JSON frame.

* ``partial_results`` counts replies that left chains in progress.
  ``refilled_lanes`` counts new tasks admitted alongside those chains.
* ``assignments`` counts worker replies, including partial replies. ``assignment_s`` measures
  dispatch through receipt on the coordinator's clock.
* ``elapsed_s`` measures worker service from unpacking through result
  serialization. It includes ``compile_s`` and ``execution_s``, the latter
  covering the compiled call through the synchronized host result.
* ``assignment_s - elapsed_s`` estimates the round trip outside worker
  service, including transport, messaging overhead and waiting for the
  event loop. This estimate excludes waiting in the queue before dispatch.
* The top-level ``coordination_s`` measures active time in the coordinator
  loop, excluding idle polling. It includes routing, scheduling and worker
  maintenance. It excludes the scientific client's planning and commits.

These clocks overlap. To estimate utilization, divide summed worker
``elapsed_s`` by worker count times wall time. A lightly utilized pool
can indicate limited ready work, variable chain lengths or time spent
waiting to commit results in task order. Concurrent scientific sessions
share the pool and all of these counters. The
`worker cost benchmark <https://github.com/Joshuaalbert/jaxns/blob/develop/benchmarks/worker_cost.md>`_
compares isolated model calls, whole draws and simultaneous runs.

Move back to local sampling
---------------------------

After the distributed run reaches its goal or a requested pause, convert its
completed state back with ``to_state``:

.. code-block:: python

   completed.to_state().save("return-to-laptop.pkl")

Copy that file and the model code back to the laptop. Then continue with a new
local checkpoint directory and your next goal:

.. code-block:: python

   from jaxns.core import NestedSampler
   from jaxns.state import State
   from problem import run_settings

   state = State.load("return-to-laptop.pkl")
   runner = NestedSampler(model=state.model, **run_settings)
   continued = runner.resume_until_goal(
       state,
       goal_cond=lambda state: state.expected_log_Z_uncert <= 0.01,
       checkpoint_dir="checkpoints/returned-local",
       checkpoint_cadence=60.0,
   )

Both conversions preserve samples, model inputs, and continuation keys.
``to_state`` rejects a distributed state with pending work. Finish resuming that
work through the distributed runner before converting it to local execution.

Stop the pool
-------------

Once the scientific script has returned, stop the workers on each node, then
the coordinator on its host:

.. code-block:: bash

   jaxns-cli --config workers.toml down
   jaxns-cli --config coordinator.toml down

The saved checkpoints remain available for the next run.
