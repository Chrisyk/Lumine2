# Lumine 2 project decisions

Improve task performance with less repeat supervision within one session. The test is A → B → A. Learn A, learn B, then return to A and retain performance. Restoring the right prompt alone proves only routing.

## Before planning or editing

On every task and resume, read this file in full. Check the latest explicit owner decisions, current fork source, tests and relevant experimental evidence before making roadmap claims or edits. Flag conflicts. Follow newer explicit decisions for scope and report any gap between intent and implementation. Update this record when a decision or verified change alters scope.

Every roadmap must address the Orca dependency, server-side transitions and Behavior Fossilization, even when deferred. Distinguish active decisions, verified implementation, separate prototypes, open questions and deferred work.

## Orca Supervisor

Keep the current reasoning Supervisor. A separately dispatched Orca Codex worker exchanges files asynchronously through an injected reviewer interface. The offline server allows one review in flight. Defer removing Orca until useful play and dynamic transitions have been demonstrated.

Lumine alone generates gameplay inputs. It keeps decoding in the current finite state machine (FSM) state while the Supervisor thinks. The previous task can still guide actions on a changed screen. Independent local safety checks gate delivery, and a review cannot expand permissions. In live play the server does not hold or change Lumine's inputs. Local safety checks gate delivery only in offline tests. An emergency stop may end a run.

## Server-side transitions

Identify tasks by objective, controls, constraints and success or failure feedback. Tasks can differ on the same HUD. A changed layout or target value can still belong to the same task. Keep game-specific shortcuts out of the generic runtime.

The server evaluates installed rules against fresh evidence. A unique eligible rule can trigger a deterministic transition. One writer validates and commits Context Bank changes between acknowledged batches. Check the current evidence, deadline, state epoch, stack and profile versions so stale replies cannot undo a switch. Escalate novelty, conflicts and stalls to reasoning, and review periodically.

A separate experimental learner inferred rules from reviewed changes. In a blind CPU study it predicted 3 of 5 post-setup changes and saved zero reviews. Count an automatic switch only when an installed rule commits a real task change without a fresh review deciding it. Exclude matches alone, repeats and predictions.

## Session memory

Start cold with an empty Context Bank. Keep learned knowledge within the session. Do not preload prior episodes, profiles, rules or answers into blind runs. Model training is out of scope.

Keep confirmed SASH history isolated by task. Hold pending images in the Observation Buffer. Review ownership retrospectively, since the active profile can lag the screen. Admit eligible turns only after valid delivery acknowledgement and explicit ownership confirmation. Validation still depends on truthful ownership claims. Identical pixels cannot prove task identity.

Context Restoration reuses a returning task’s compatible confirmed history. Opt-in Context Backfill temporarily adds a bounded set of verified images from before the incoming task was confirmed. It transfers no prior assistant responses.

## Behavior Fossilization

The research goal is to distill observed actions and independently verified outcomes into restricted, versioned procedures. Replace changing values with variables. Record eligibility, expected effects, recovery, exit conditions and counterexamples. Never replay input macros. Freeze and test on held-out cases, reuse only verified branches within the session and fall back to reasoning on contradiction. Full automatic extraction and gameplay benefit remain open.

## Evidence and checks

Separate CPU mechanism tests, native model behavior and gameplay outcomes. Compare matched runs with rules on and off, then separately with procedures on and off. Report committed transitions, false switches, reviews saved, correct actions actually delivered, independently measured outcomes and side effects.

An offline native study tested whether Context Backfill helped recover a hidden target’s direction after a delayed switch to B. The benchmark required empty confirmed B history throughout 13 decisions. Backfill supplied the cue for four decisions. On decisions 5–13, decoder inputs and replies were identical across the three delayed conditions in all 108 matched comparisons. More blank frames cannot establish cue-based recovery time. It remains unknown.

Before native tests, trace actual decoder inputs for every scored decision in a small matched CPU example. Follow cue expiry and history eviction. Identify what evidence can still change the choice. Confirm only eligible, acknowledged turns with truthful, explicit task ownership. Keep temporary images and held proposals out of confirmed history. Earlier confirmation can cut cue exposure short. A retained reply can repeat a mistake. Test independent recovery with fresh evidence or directional feedback. Balance mirrored controls, report held proposals separately from eligible actions and count misses as unrecovered.

Run the smallest authorized test that answers the question within safety and permission limits. Keep unrelated workloads and optional reviews off the critical path. Report purpose, design and results in order. Share recorded observations promptly with deviations. Explain how weak calibration limits interpretation. Assess formal validity separately from any later teardown failure.

See [terminology](docs/terminology.md) and [the offline implementation](server/sash/continuous/) for review and routing (`reader.py`, `supervisor.py`, `fsm.py`), task history (`bank.py`, `history.py`) and Backfill (`recovery.py`). Run the [CPU tests](server/tests/continuous/) from the repository root with Pillow installed.

```sh
cd server && python -m unittest discover -s tests/continuous -t tests
```
