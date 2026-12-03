# CuQML beside CUDA-Q
This page is one run of {{cite:docs/src/sample.py}} at one commit, stamped here.

{{table:stamp}}

{{cell:example}}

**Legend.** A block of code is a cell of that script as it ran, then what it printed; a table of results was printed by the same run, and only the table of what is not done is written by hand. An id names one thing the run did or one place on the page: `chk-` a check against CUDA-Q, or against what its line names, or a plain fact of the run; `ref-` a refusal provoked on purpose; `prb-` a probe, printed whatever its outcome; `not-` a row of what is not done; `call-` an entry. In a cell's output `ok` opens a record that held and no mark a probe; a check ends in the largest difference, the bar, and where in `verify/` the bar was read, or in `equal` or `holds`; an exception is its type, `names cuqml` where its text holds the word, then its text. An entry says what is the same as the CUDA-Q call beside it and what differs, runs the calls that work, then each wrong call with what it raised and the right call. Helpers, bars, seed, shot count and configurations are in the last section, the script's imports with the import orders ({{ref:ref-import-order}}). A repository file name — alone, or followed by `›` and a heading or by `::` and a name — is a citation at the stamped commit: the page points there and does not restate it.

**Find**, by what you want or by name:

- a batch of expectation values, or a gradient in torch — `cuqml.observe_batch`: {{ref:call-observe-batch}}
- the state on the GPU, or `amplitude`, `amplitudes`, `to_numpy` — `cuqml.get_state_batch`: {{ref:call-get-state-batch}}
- shots per row, or `most_probable`, `count`, `expectation`, `get_marginal_counts` — `cuqml.sample_batch`: {{ref:call-sample-batch}}
- a layer — `cuqml.TorchLayer`: {{ref:call-torchlayer}}
- a circuit too wide for a state vector, `fp64`, the import order, or the targets `cuqml` and `cuqml-tensornet`: {{ref:call-targets}}
- "is it supported": the table that starts at {{ref:not-circuit-api}}
- "I got an error": the message index at {{ref:call-lookups}}, every error this run met; one out of a `cudaq.*` call reads like {{ref:ref-tn-get-state}}
- "no error, and not what I meant": the probes that raised nothing — {{probes:quiet}}

To reproduce this run, build the engine as {{cite:README.md › Install}} describes; how it works is {{cite:docs/how-it-works.md}}; every speed, its losing cells and how to quote one are {{cite:benchmarks/README.md}}; the state vector's gate list is the output of {{cite:verify/gate_support.py}}. The checks on this page are illustrations at small sizes on one machine; the standing evidence is {{cite:docs/procedure.md › A4. The scripts}}.

## 1 · What was added
Each CUDA-Q call you already have, beside what to write instead and what each returned in this run. Every name in a row is the example's; the last column is what to watch for, by id.

{{table:map}}

Held identical to CUDA-Q on `cuqml`, each by the check named: qubit order {{cite:verify/gate_support.py}}, global phase {{cite:verify/equivalence.py::check_get_state_phase}}, basis-state order {{cite:verify/equivalence.py::check_amplitude}}, sample-key order {{cite:verify/sampling.py::check_convention}}, the meaning of `shots_count` {{cite:verify/equivalence.py::check_shots_non_positive_is_exact}}, parity sign {{cite:verify/equivalence.py::check_sample_expectation}}, a measuring kernel's refusal {{cite:verify/equivalence.py::check_observe_measured}}. On `cuqml-tensornet`, values, amplitudes with their phase and shots are held to CUDA-Q by {{cite:verify/tensornet.py::check_gates}}, {{cite:verify/tensornet.py::check_amplitudes}} and {{cite:verify/tensornet.py::check_sampling}}. The same additions by capability, not by call: {{cite:README.md › What cuqml adds}}.

## 2 · What is not done
Not all of it: {{cite:docs/known-limits.md}} lists more. Each row ends where the repository records it, in the repository's own word where it gives one. *refused*: it raises, with the message under the id where this run provoked it; *absent*: cuqml has neither a name nor a refusal of its own for it; *elsewhere*: CUDA-Q does it and cuqml adds nothing.

| id | not done | status | reach for instead | shown by the run | recorded in |
|---|---|---|---|---|---|
| {{id:not-circuit-api}} | a circuit API | absent | `@cudaq.kernel` | {{ref:chk-surface-names}} | {{cite:README.md › What comes from CUDA-Q unchanged}} |
| {{id:not-run-batch}} | a batched `cudaq.run` | absent | `cudaq.run` on `cuqml` | {{ref:ref-absent-name}} | {{cite:docs/known-limits.md}} |
| {{id:not-optimisers}} | optimisers of its own | absent | `torch.optim` | {{ref:chk-surface-names}}, {{ref:chk-app-loss-fell}} | {{cite:README.md › observe_batch}} |
| {{id:not-argument-types}} | a value per row for a fixed argument, such as an `int`; the types the cited section refuses | refused | a call per value; a capture from Python | {{ref:ref-kernel-argument-type}} | {{cite:docs/api.md › Kernel arguments}} |
| {{id:not-angle-forms}} | angle arithmetic with no derivative | refused | compute it in torch | {{ref:ref-angle-arithmetic}} | {{cite:verify/angles.py::check_refusals}} |
| {{id:not-gradient-of-a-draw}} | a gradient of samples, of a shot estimate, of a collapse | refused | a `shots_count` that is exact; `.detach()` | {{ref:ref-shots-grad}}, {{ref:ref-sample-grad}}; the collapse cited only | {{cite:README.md › sample_batch}}; {{cite:verify/equivalence.py::check_measured_refuses_grad}} |
| {{id:not-second-derivative}} | second derivatives, state vector | refused | `cuqml-tensornet` | {{ref:ref-second-derivative}} | {{cite:verify/gradients.py::check_second_derivative_refused}}; {{cite:verify/tensornet.py::check_second_derivatives}} |
| {{id:not-matrix-angle}} | state vector: a rotation or `u3` under five or more controls, with its angle from an argument | refused | `cuqml-tensornet` | {{ref:ref-matrix-angle}} | {{cite:verify/angles.py::check_angle_held_by_a_matrix}} |
| {{id:not-nonunitary}} | a non-unitary custom operation | refused | — | {{ref:ref-nonunitary}} | {{cite:docs/api.md › Custom operations}} |
| {{id:not-custom-shapes}} | state vector: a custom operation on more targets or under more controls than the cited section lists | refused | — | cited only | {{cite:docs/api.md › Custom operations}} |
| {{id:not-state-init}} | a state from the caller's amplitudes | refused | `qpp-cpu`, `nvidia` | {{ref:ref-state-init}} | {{cite:README.md › What comes from CUDA-Q unchanged}} |
| {{id:not-noise}} | noise | refused | CUDA-Q's own targets | {{ref:ref-noise}} | {{cite:docs/api.md › Noise}} |
| {{id:not-conversion}} | casting a tensor for the caller | refused | cast at the boundary; `option=` | {{ref:ref-layer-dtype}} | {{cite:verify/fp64.py::check_refusals}} |
| {{id:not-device}} | moving a tensor to the GPU for the caller | refused | `.cuda()` | {{ref:prb-cpu-tensor}}, {{ref:prb-layer-on-cpu}} | {{cite:verify/arguments.py::check_boundary_refusals}} |
| {{id:not-spill-or-slice}} | what does not fit — one row, a batch of whole states, a contraction: no host spill, no sliced contraction; a batch of expectation values or of shots on the state vector runs in slices ({{cite:verify/gradients.py::check_oversized_observe}}, {{cite:verify/sampling.py::check_slices}}) | refused | what the message names | {{ref:ref-memory-width}}, {{ref:ref-memory-batch}}, {{ref:ref-memory-depth}} | {{cite:verify/gradients.py::check_oversized_remedy}}; {{cite:verify/tensornet.py::check_refusal_remedies}} |
| {{id:not-auto-target}} | choosing the engine by qubit count | absent | name the target | {{ref:ref-memory-width}} | {{cite:README.md › The tensor-network target}} |
| {{id:not-cpu}} | CPU execution | absent | `qpp-cpu` | the targets table at {{ref:call-targets}} | {{cite:cuqml/cute/cuqml.yml}} |
| {{id:not-many-gpus}} | several GPUs | absent | — | cited only | {{cite:docs/known-limits.md}} |
| {{id:not-tn-whole-state}} | tensor network: the whole state | refused | `cuqml` | {{ref:ref-tn-whole-state}}, {{ref:ref-tn-layer-state}}, {{ref:ref-tn-get-state}} | {{cite:README.md › The tensor-network target}} |
| {{id:not-tn-collapse}} | tensor network: a collapse in a kernel | refused | `cuqml` | {{ref:ref-tn-run}} | {{cite:verify/tensornet.py::check_torch_refusals}} |
| {{id:not-tn-wide-outcomes}} | tensor network: outcomes wider than one `int64` | refused | `cudaq.sample` there | cited only | {{cite:verify/tensornet.py::check_torch_refusals}} |
| {{id:not-tn-not-built}} | tensor network: approximation, and the cited "Not built" list | absent | — | cited only, not rewritten | {{cite:docs/api.md › The tensor-network target}} |
| {{id:not-more-accessors}} | the rest of `State` and `SampleResult` | absent | torch on the tensor | {{ref:chk-surface-accessors}} | {{cite:README.md › Result accessors}} |
| {{id:not-faster-elsewhere}} | being faster where there is nothing to add | elsewhere | `nvidia`, `tensornet` | nothing refused | {{cite:README.md › Benchmarks}}, no number restated |

## 3 · Package, targets, the surface at a glance
{{id:call-targets}} · Everything reached before a kernel is called: the surface as Python reports it, the four configurations, each call on each of them, CUDA-Q's `nvidia` and `tensornet` describing themselves, the import orders ({{ref:ref-import-order}}, {{ref:ref-import-unseen}}), and what does not fit.

- the target and its precision are read at every call, not when a kernel or a layer is made: {{ref:chk-app-fp64}}, {{ref:chk-app-engine}}

{{cell:surface}}

{{table:targets}}

A cell of the next table is the largest difference from CUDA-Q on `qpp-cpu` and its bar, or the id of the refusal met there.

{{table:tour}}

{{table:neighbours}}

{{cell:imports}}

{{cell:memory}}

Why there are two precisions, what the second target is for, and where CUDA-Q's own stays the right tool: {{cite:docs/api.md › Precision}}, {{cite:README.md › The tensor-network target}}. Selection is pinned by {{cite:verify/fp64.py::check_selection}} and {{cite:verify/tensornet.py::check_selection}}; measured in {{cite:benchmarks/README.md › tensornet_sweep.py}} and {{cite:benchmarks/README.md › fp64}}.

## 4 · Kernel arguments beside `cudaq.observe`'s
{{id:call-arguments}} · How a kernel's arguments are passed. **Beside CUDA-Q:**

- *same* — the arguments go in the kernel's own order, an `int` as one plain value, and an angle may be arithmetic on them: {{ref:chk-arguments-values}}, {{ref:chk-arguments-fixed}}
- *differs* — a batch is a leading axis on an argument's tensor, and a tensor without one is one row: {{ref:chk-arguments-values}}, {{ref:prb-one-vector}}
- *differs* — one tensor can serve every row, and its gradient is then the sum over the rows: {{ref:chk-arguments-shared}}
- *differs* — arithmetic with no derivative is refused: {{ref:ref-angle-arithmetic}}

{{cell:arguments}}

**Read more.** How a kernel's arithmetic becomes torch: {{cite:docs/how-it-works.md › From a CUDA-Q kernel to a differentiable program}}. The other argument refusals are pinned by {{cite:verify/arguments.py::check_refusals}}; a batch past the launch limit by {{cite:verify/large_batch.py}}; measured in {{cite:benchmarks/README.md › kernel_form_sweep.py}}.

## 5 · `cuqml.observe_batch` beside `cudaq.observe`
{{id:call-observe-batch}} · Beside `cudaq.observe` and `cudaq.gradients`. **Beside CUDA-Q:**

- *same* — the argument order and CUDA-Q's own operator ({{ref:chk-arguments-values}}); what `shots_count` means ({{cite:verify/equivalence.py::check_shots_non_positive_is_exact}}); a measuring kernel refused in `cudaq.observe`'s own words: {{ref:ref-measured-observe}}, {{ref:chk-measured-words}}
- *differs* — the result is a tensor with a batch axis and an autograd edge ({{ref:chk-app-batch}}, {{ref:chk-app-gradient}}); `diff_method` chooses between two gradients that agree ({{ref:chk-grad-controlled}}); a gradient of a shot estimate is refused: {{ref:ref-shots-grad}}
- *differs deliberately* — through a controlled rotation both gradients agree with `CentralDifference`, where CUDA-Q's `ParameterShift` does not: {{ref:chk-grad-crx}}, {{ref:chk-two-term-off}}; a called kernel's measurement, which `cudaq.observe` collapses call by call, is refused: {{cite:verify/equivalence.py::check_called_measurement_refused}}

{{cell:gradient-gates}}

{{cell:observe-refused}}

**Read more.** Why a controlled rotation takes four terms, and what `shots_count` means: {{cite:README.md › observe_batch}}. Pinned by {{cite:verify/gradients.py::check_shift_four_term}}, {{cite:verify/equivalence.py::check_shots_distribution}} and {{cite:verify/tensornet.py::check_replay}}; measured in {{cite:benchmarks/README.md › qml_sweep.py}} and in {{cite:benchmarks/README.md › vqa_sweep.py}}, which holds the cells it loses. The fixed gates under controls the adjoint gradient is checked through, in any order of their controls: {{cite:verify/gradients.py::check_through_controlled}}, {{cite:verify/gradients.py::check_unordered_controls}}.

## 6 · `cuqml.get_state_batch` beside `cudaq.get_state`
{{id:call-get-state-batch}} · Beside `cudaq.get_state` and `cudaq.State`; the one place the two targets return different things. **Beside CUDA-Q:**

- *same* — the amplitudes with their phase ({{ref:chk-app-state}}; {{cite:verify/equivalence.py::check_get_state_phase}}), and a basis state spelled as `cudaq.State.amplitude` spells it: {{ref:chk-basis-order}}; on `cuqml`, a qubit measured in the kernel or one it calls collapses there, a draw per row: {{cite:verify/equivalence.py::check_random_states}}
- *differs* — the state is a tensor on the GPU, and so is what `amplitude` and `amplitudes` return, each with its autograd edge: {{ref:chk-amplitude-edge}}
- *differs* — on `cuqml-tensornet` the result is no tensor, and `to_numpy` is refused: {{ref:ref-tn-whole-state}}

{{cell:state}}

**Read more.** The reasons are {{cite:README.md › get_state_batch}} and {{cite:README.md › Result accessors}}. Basis-state spellings are pinned by {{cite:verify/equivalence.py::check_basis_states_strict}}, the state that holds no amplitude by {{cite:verify/tensornet.py::check_amplitudes}}; measured in {{cite:benchmarks/README.md › qsvm_sweep.py}}.

## 7 · `cuqml.sample_batch` beside `cudaq.sample`
{{id:call-sample-batch}} · Beside `cudaq.sample` and `cudaq.SampleResult`. An outcome is an integer that reads as `cudaq.sample`'s key, and that key is the string `amplitude` takes; the state tensor's index reads the other way ({{ref:prb-bit-order}}). **Beside CUDA-Q:**

- *same* — the key order ({{ref:chk-sample-key}}), what the kernel's own `mz` decides ({{cite:README.md › sample_batch}}), and a seed given by `cudaq.set_random_seed` once the target is selected: {{ref:chk-seed-repeats}}, {{ref:prb-seed-before-target}}
- *differs* — per-shot outcomes with a batch axis ({{ref:chk-sample-key}}), a refusal where a gradient is asked for ({{ref:ref-sample-grad}}), and accessors on the returned object only: {{cite:README.md › Result accessors}}

{{cell:sample}}

**Read more.** The three readings of one `mz` are {{cite:README.md › sample_batch}}; seeding is {{cite:docs/api.md › Seeding}}. Mid-circuit measurement and `reset` are pinned by {{cite:verify/sampling.py::check_midcircuit}} and {{cite:verify/sampling.py::check_reset_mixed}}; the only published sampling times are {{cite:benchmarks/README.md › Shots}}.

## 8 · `cuqml.TorchLayer` beside a layer written by hand
{{id:call-torchlayer}} · Beside the layer a CUDA-Q user writes by hand; the one name with no CUDA-Q call beside it. **Beside that layer:**

- the kernel takes one `list[float]`, inputs then weights, which it has to read in full, and fixed arguments as `args=`: {{ref:ref-layer-kernel}}, {{ref:ref-layer-unread}}
- the input's leading axes are carried through to the output: {{ref:chk-layer-outputs}}
- three outputs — observables, chosen amplitudes, or the state where the target holds one: {{ref:ref-tn-layer-state}}
- the weights start `float32` on the CPU, and a forward needs them on the input's device and at the target's precision: {{ref:prb-layer-on-cpu}}, {{ref:ref-layer-dtype}}

{{cell:layer}}

**Read more.** The reasons are {{cite:README.md › TorchLayer}}. The layer a CUDA-Q user writes without it is the baseline of {{cite:benchmarks/README.md › hybrid_sweep.py}}, to be read before quoting it. The whole-model gradient is pinned by {{cite:verify/gradients.py::check_hybrid}}.

## 9 · CUDA-Q's own calls on the two targets
{{id:call-plain-cudaq}} · Everything else, from CUDA-Q: call by call and target by target, including where it does not.

{{code:program}}

{{table:program}}

{{cell:program-refused}}

Which calls these are: {{cite:README.md › What comes from CUDA-Q unchanged}}. Standing checks: {{cite:verify/verify_api.py::check_state_accessors}}, {{cite:verify/verify_api.py::check_run}}, {{cite:verify/tensornet.py::check_cudaq_refusals}}.

## 10 · An application, end to end
A hybrid classifier, built in the order a developer builds it.

Start from the call you have, `cudaq.observe` on one row, then hand `cuqml.observe_batch` the whole batch and take its gradient. Reads {{ref:call-arguments}}, {{ref:call-observe-batch}}.

{{cell:app-start}}

Put the same kernel between two `torch.nn.Linear` layers as a `cuqml.TorchLayer`, and train the model with `torch.optim.Adam`. Reads {{ref:call-torchlayer}}.

{{cell:app-model}}

Check the trained layer against CUDA-Q: its outputs, and the gradient of a fixed readout. Reads {{ref:call-torchlayer}}.

{{cell:app-check}}

Read the trained circuit three ways: its state, its shots, and an expectation value estimated from shots. Reads {{ref:call-get-state-batch}}, {{ref:call-sample-batch}}.

{{cell:app-read}}

Change the precision, then the target, under the same model. Reads {{ref:call-targets}}, {{ref:call-torchlayer}}.

{{cell:app-precision-target}}

Widen the kernel past what a state vector holds ({{ref:ref-memory-width}}), train the same model code on `cuqml-tensornet`, and read amplitudes and shots from it. Reads {{ref:call-targets}}, {{ref:call-get-state-batch}}, {{ref:call-sample-batch}}.

{{cell:app-wide}}

Close the wide step against CUDA-Q's own `tensornet` at the same precision. Reads {{ref:call-plain-cudaq}}.

{{cell:app-wide-reference}}

Training on `observe_batch` directly is {{cite:README.md › observe_batch}}. At the wide steps' width, values and their gradient are pinned by {{cite:verify/tensornet.py::check_wide}}, amplitudes by {{cite:verify/tensornet.py::check_amplitudes_wide}} and shots by {{cite:verify/tensornet.py::check_sampling}}; the layer, the optimiser and the accessors at that width are checked by this run alone. The call times are not benchmarks: {{cite:benchmarks/README.md › Reading the numbers}}.

## 11 · Lookups and the run record
{{id:call-lookups}} · From an error text to its entry. The index is every error this run met, by type, first words and last; a message's numbers are this run's, and the engine makes refusals this run did not meet.

{{index:messages}}

**Not exercised by this run**, each line about the run, none about the engine:

- an unbuilt target: {{cite:README.md › Install}}
- kernel forms — a kernel that branches on a parameter value, a kernel not defined in a file, an argument-fed `exp_pauli` ({{cite:verify/tensornet.py::g_exp_pauli}}), a custom operation beyond two targets ({{cite:docs/api.md › Custom operations}})
- a layer's `args=`: {{cite:verify/arguments.py::check_fixed_sampled_and_layered}}
- sizes — a state-vector adjoint pass that does not fit ({{cite:verify/gradients.py::check_oversized_observe}}), a batch past the launch limit ({{cite:verify/large_batch.py}}) or of zero rows ({{cite:verify/tensornet.py::check_zero_rows}})
- CUDA-Q's own ways to fit more — `nvidia` spilling to the host; `tensornet` slicing a contraction ({{cite:README.md › The tensor-network target}})
- another GPU, and any comparison of speed: {{cite:benchmarks/README.md › Reading the numbers}}

{{table:helpers}}

{{table:record}}
