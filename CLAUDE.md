# CuQML — design methodology

> **Read-only.** This file is the shared reference for humans and agents alike, and it is
> not edited in passing. A change here is a change to the project's rules: the human makes
> it, deliberately, as a §10 decision.

**CuQML: A CUDA-Q Backend for Scalable Quantum Machine Learning and Hybrid Programming.**

That line is the scope. Every rule below serves it, and §2 fixes what it means in relation
to CUDA-Q: a *backend* that adds only what CUDA-Q does not cover well.

Rules for building and extending this codebase. They apply to every part of it, and to
anything added later — a new backend, including tensor networks and multi-GPU scaling,
noise modelling, new precisions, new hardware — without exception.

These rules are the design methodology: the spirit of the project, its position beside
CUDA-Q and its strategy. How they are applied to a change — where work goes, what a change
owes, how it is verified, decided and handed over — is in `docs/development.md`, which
follows this file.

## 1. Clean, elegant, simple, optimised

Code, comments, docstrings, READMEs, the Dockerfile and the environment are held to the
same bar. Prefer the smaller construction. Delete what is no longer true rather than
leaving it to rot beside what replaced it — a stale comment outlives the code it described
and is worse than none.

Keep the structure that exists: the engine under `cuqml/`, kernels under `cuqml/cute/`,
checks under `verify/`, measurements under `benchmarks/`. New work finds a home in that
shape rather than adding a new top-level idea.

A new folder is not forbidden, but it is never quiet: it is a decision for the human (§10),
proposed as `docs/development.md` says.

Setup stays simple, and stays that way as the project grows. No environment variables, no
configuration files to hand-edit: the build discovers its own toolchain and sizes itself to
the machine, and when something is genuinely missing it says which thing. The container
carries CUDA-Q, torch and a compiler — nothing else. An extension is where the pressure to
add a switch comes from, and it gets none: a new backend brings no environment variable, no
flag, no configuration file and no extra dependency in the container. If it cannot be
selected and sized the way the existing one is, it is not ready.

## 2. Complement CUDA-Q; never reinvent it

CUDA-Q owns circuits, gates, sampling, execution and its own optimisers. CuQML adds only
what CUDA-Q does not cover well, and takes everything else from CUDA-Q unchanged.

- Integrate natively: register as a CUDA-Q target so a user reaches it through
  `cudaq.set_target`, not through a parallel API.
- Match CUDA-Q's conventions — naming, qubit ordering, argument shapes, error behaviour —
  so results are comparable amplitude-for-amplitude, not merely up to a convention.
- Keep the public surface as small as the job allows, and make each symbol's name say how
  it differs from the CUDA-Q call it sits beside.

## 3. Strengthen CUDA-Q's weaknesses; stay out of the way of its strengths

The goal is not to beat official CUDA-Q across all aspects. It is to complement it.

- Concentrate on what CUDA-Q has not supported. Do not diverge from what CUDA-Q already
  supports well — a second implementation of a solved problem is a divergence risk, not a
  feature.
- Leave room for CUDA-Q to serve developers where it already serves them: a workload with
  nothing for CuQML to add should be able to switch to an officially optimised backend and
  lose nothing by it.
- Do not over-optimise for one application, algorithm or benchmark. §4 forbids the engine
  recognising a named workload; this is the same rule applied to what gets built at all.
- Build for an actual need — a developer adopting this backend, or a demanding application
  that cannot be served today. Not the need of whoever happens to be in the session, and not
  an agent's own momentum. A suggestion is a proposal, and a proposal with no user behind it
  is declined: what gets confirmed is the need, not that the suggestion sounded reasonable.

## 4. Compose from generic primitives

Building blocks are low-level, non-overlapping and generic. Two primitives that could be
one are a defect; one primitive doing two jobs badly is also a defect. A new primitive
earns its place only when collapsing it into an existing one would cost correctness,
memory or bandwidth — not merely lines. The default answer to a proposed primitive is no,
overturned by a measurement and never by an argument.

Primitives are chosen by *structure* — access pattern, data layout, arithmetic shape —
never by circuit, algorithm or application. Nothing in the engine recognises a named ansatz,
a named algorithm or a named workload: the name of a circuit, an algorithm or a benchmark
appearing anywhere under `cuqml/` is a defect on sight, whatever it does there. Features are
realised by composing primitives at the boundary, not by adding a higher-level entry point
that only one use case can call.

Stay generic across hardware: no assumption about a specific GPU architecture, capability
or vendor extension in the primitive layer. Where hardware-specific behaviour is genuinely
required, it belongs behind the same interface as everything else, selected at dispatch —
and something that exists for one architecture alone is a dispatch case, never a second
interface.

## 5. Verify against CUDA-Q, never against a hand-written expectation

Correctness is established by agreeing with CUDA-Q's own simulator on the same input — the
call that means the same thing, the corresponding and equivalent API. A hand-written expected
value only encodes the author's belief, and a convention that shifts underneath it fails
silently.

- Comparisons must be mathematically the *same object* with the *same precision*, not
  merely convenient — an exact method is compared against an exact method.
- Measurements self-check: a benchmark compares results as well as timings and reports a
  disagreement instead of a speedup, so a fast wrong answer can never be published as a win.
- Report what was measured, including the cases where CuQML loses. A suite that shows only
  its own best cases is not evidence. A reported win has to hold across generic scenarios,
  not only in the configuration it was tuned on — a speedup that survives nothing but its
  own sweep is a measurement artefact, and publishing it is worse than publishing nothing.
- Losing cells stay in the table and need no apology. The goal is not to beat official
  CUDA-Q across all aspects but to complement and strengthen its weaknesses (§3, §4), so a
  case where CUDA-Q is faster is the suite working, not the suite failing.
- Numbers, tables and figures come from one run, not from transcription.

**When CUDA-Q cannot be the reference.** Rarely the corresponding call is wrong itself, and a
check built on it only confirms that two things agree about a wrong answer. The workaround
then lives in `verify/`: a reference derived mathematically and correct by construction —
still not a hand-written expectation. Only the reference changes; the engine still maps to
CUDA-Q (§2). Reach for it only where the CUDA-Q behaviour is genuinely not correct and
significantly less performant, double-checked against CUDA-Q first and never inferred from a
failing test.

## 6. `verify/` is append-only

Checks are added, never deleted: a removed check is a result that quietly stops being
verified, and nothing in the repo will say so. New work arrives with new checks, so the
verified surface grows with the code. How a check is added, and how one believed wrong is
fixed, is in `docs/development.md`.

## 7. Everything added clears the whole bar

Before any functional addition — code, API, feature — is considered done:

- it passes every script in `verify/`, not only the one written for it;
- it leaves the behaviour of existing functions and APIs unchanged;
- it costs no performance in the generic case, whatever it gains in its own.

A change that improves its own case and slows the rest is not finished.

How this is shown is in `docs/development.md`.

## 8. Fail loudly, by name

Returning a result under a label it does not meet is the one outcome worse than refusing —
whether the mismatch is one of precision, accuracy, method, backend or shape. So: no silent
fallback, no silent widening, no silent substitution, no silent degradation.

Anything that cannot be honoured raises, and says both what was asked for and what was
missing. An operation with no implementation names itself. An unsupported dtype is refused,
not converted. A request outside what the target supports — a noise model it has no kernels
for, a size that cannot fit — says what it needed. An unknown internal case raises rather
than taking a default.

The reason is the same in every instance: a wrong answer that looks plausible is invisible,
and the further downstream it surfaces, the longer it has already been believed.

## 9. Clean up regularly; decide the collapse with the human

Cleanup happens on a regular basis, with functionality and performance unaffected — §1
applied over the life of the repo, not only at the moment of writing. Where files overlap in
what they do, propose collapsing them into one; the final decision is the user's (§10).

Collapsing is §4 applied after the fact: two primitives that could be one are a defect, and
what comes out of the merge still has to be low-level, non-overlapping and generic — not a
wrapper keeping both paths alive behind a single name.

Every removal or collapse then clears §7's bar again: a refactor that is not re-verified is
an unverified result wearing the old result's evidence. When a clean-up is raised, and how
it proceeds, is in `docs/development.md`.

## 10. Working together

- **Re-read this file during a session, not only at the start of one.** It is the shared
  reference for both sides, and a long session drifts from a rule it read once.
- **Confirm at decision points, and wait for the answer.** Before: changing scope, choosing
  between designs, adding anything to the public surface, adding a top-level folder (§1),
  building something no actual need calls for (§3), removing or deprecating a capability, and
  any destructive or irreversible action. These are decisions, not steps, and none of them is
  an agent's to take: silence is not consent, and a plausible reason is not a mandate. Routine
  edits inside an agreed plan proceed without asking — and where it is unclear which side of
  that line a change falls on, it is a decision.
- **Stay awake.** AI makes mistakes and gives confident, incorrect suggestions. Nothing here
  is correct because an agent said so: correctness is §5's checks, and a suggestion that
  contradicts §1–9 is wrong however reasonable it reads. An agent can also run in the wrong
  direction for a long stretch while every individual step looks fine — and recovering from
  that is expensive in tokens and far more expensive in **human time**. Catching it early is
  cheap, which is what §10's confirmations and the re-reads above are for.
- **Check the product, the process and the performance at every pass.** Planning, building
  and verifying are one loop, and each turn of it is reviewed three ways. *Product*: is the
  plan, the code, the number itself right (§5, §7)? *Process*: was it reached the claimed
  way — the check run rather than assumed, the measurement taken rather than argued (§4),
  the number from this run rather than transcribed (§5)? *Performance*: is the collaboration
  serving the work — direction still the agreed one, decisions surfaced, what was skipped
  said plainly? The three fail differently and are fixed differently, so a review that ends
  in accept-or-reject spends the turn and buys nothing: name which one failed, and the next
  pass starts from the fix rather than from scratch.

How a decision is put and recorded, who verifies a change and what is handed over are in
`docs/development.md`.

Project records (status, development and verification procedures, known limits) are linked
from the table at the end of `README.md`.
