# Task context in Lumine 2

A clue flashes while task A is active. By the time the Supervisor selects B, the clue is gone. **What should B see, and what should A remember when it returns?**

This guide describes a separate CPU prototype with optional visual recovery, off by default. This fork documents the experiment without integrating or deploying it. Upstream supplies [SASH inference](../server/README.md) and its [history model](../server/docs/ARCHITECTURE.md#architecture).

## Two paths through one observation

![The control loop reads the active profile, decodes and guards delivery. A parallel Supervisor reviews evidence and sends a decision back to the loop for validation between decodes.](task-paths.svg)

- **Context Switching** changes the active prompt and history before the next decode. A new profile can start empty.
- **Context Backfill** is the optional component that holds eligible images for the destination. **Context Backfilling** supplies relevant observations captured before the Supervisor confirmed task ownership. It adds images temporarily to the current user message.
- **Context Restoration** brings back a returning profile’s own compatible history. **History Isolation** keeps confirmed pairs under their owner. A delayed switch can still expose the outgoing history while the new task is on screen.

## A → B → A in two checks

![A has confirmed turn 2. B flashes at 3. A review at 4 sees 3 and 4 while observations 5 through 7 arrive. B gets images 3 and 8, then 3 and 9. A separate return check shows A with 2 and 10.](task-switch.svg)

**Read the numbers as capture indices.** In the exact handoff test, the review at 3 became stale. At 4 the query was blank where the cue had been. The reviewer inspected cue 3 and blank 4 before acknowledgements for 5–7 arrived. Those newer observations did not extend the snapshot. The reviewer assigned only [3, 4] to B. The reply arrived after 7 and the loop applied it before decoding 8.

| B decode | Backfill off | Backfill on | Guard with backfill |
| --- | --- | --- | --- |
| 8 | `[8]` | `[3, 8]` | Held idle |
| 9 | `[9]` | `[3, 9]` | Allowed six simulated slices |

B had no confirmed pairs. Blank 4 matched each current image exactly, so the decoder saw only the cue and the current blank in one user message. No A-specific prompt, assistant reply or invented turn crossed over. In a **separate return check**, A’s confirmed pair at 2 and current image 10 produced `[2, 10]`. B’s temporary images disappeared.

**Retrospective Boundary Detection** means looking back at reviewed observations to find where the destination task began. Here the reviewer identified 3 as B’s first supported capture. A switch at 8 alone cannot recover that missing clue. When B briefly changes to C and back, a conservative reviewer can use only the final uninterrupted B run and lose the earlier clue.

## Who decides and who remembers

The **Supervisor** reviews a bounded request asynchronously and proposes routing, rules and explicit ownership. The **decoder** runs inference on the assembled input and proposes actions. The continuous finite-state machine (FSM) owns the control state. Only its control thread commits decisions. The independent **action guard** checks whether a batch may be delivered.

A **Task Profile** binds a task name and version to a prompt and its own history within a stack of tasks. The **Context Bank** holds those profiles, the active stack and checkpoints in one session. A changed ancestor version or incompatible parent invalidates inherited history.

**SASH** means **Sliding-And-Sawtooth Hybrid** inference. Upstream combines recent observation–action pairs with longer-lived reasoning episodes. The experiment keeps up to three thought pairs and two recent action pairs per profile. A new thought starts a fresh action window.

### Continuous loop

Conceptual pseudocode for ordinary observations. An outstanding request lets decoding continue. A pending verdict pauses delivery. Unsafe or unknown screens and terminal states stop the loop.

```text
for each capture:
  stop if unsafe or timed out
  if reply: try validated commit
  else: check rules, queue review
  if ambiguous: pause and reset
  load active prompt and pairs
  add current user with extras
  proposal = decode(input)
  guard and preflight proposal
  if eligible and full ACK:
    log pair and image separately
  else: break visual continuity
```

An **acknowledgement (ACK)** records delivery of the matching batch. Even an idle batch can qualify. It proves neither successful execution nor task ownership. The speculative **Observation Buffer** keeps the latest eight eligible images, oldest out first. The separate turn journal keeps four recent candidates and can pin up to four for a review.

### Confirmation and restoration

```text
check ticket, time and session
check epoch, profiles and stack
check instruction and screen
reject over four excursions
verify pinned ownership claims
validate any backfill claim
in one transaction:
  merge owned pairs by index
  replay in order through SASH
  if restore: verify checkpoint
  apply profile operations
  select active history
replace extras on transition
```

Match up to four individual claims to the original request and pinned pairs. Restore checks a digest of the stack, prompt and saved pairs. Keeping a task can confirm the request’s latest turn. Switching can confirm only earlier outgoing turns before any visual boundary. Omitted turns stay unconfirmed. Silence grants no ownership.

## Which images survive review

The ordinary request fixes up to four frames for turn ownership. It cannot authorize visual recovery alone. The reviewer separately reads acknowledged images using the original nonce and ticket. **A first read freezes a snapshot.** New arrivals do not change that read. A refresh replaces it and requires the newest receipt proof, even when the pictures match. It never extends the deadline. An unseen arrival cannot be claimed by guessing its digest.

```text
reviewer:
  locate first supported cue
  attest each chosen image
on ready transition:
  verify destination and read
  start at claimed boundary
  require increasing indices
  check RGB digests and age
  reject unseen or lost images
  reject overlap with ownership

for up to four decodes:
  recheck binding and clearance
  skip expired or old images
  drop duplicate extras
  fit extras in unused slots
  prepend in capture order
  if prefix exceeds capacity:
    retry original input once
```

- **Budget.** Match the destination name, version and prompt. Verify lineage, epoch and revision. Skip indices at or before the last confirmed user turn. Drop exact duplicates of the current image. Add at most two images within three total.
- **Age and crowding.** Lifetime from capture is the smaller of eight seconds and the review timeout plus review interval. Check it at selection and use. A snapshot cannot rescue an eviction. A fifth distinct intervening change already exceeds the review limit. Under pressure, favor distinct images and preserve the boundary when possible. One crowded test gave `[3, 7, 8]`. Subtle clues can still lose a slot. A larger existing SASH input stays intact.
- **New arrivals.** A strong unexpected change can invalidate a pending route. Gaps, partial ACKs or changed clearance break visual continuity. Conflicting rules pause delivery and invalidate the review. A pending verdict clears candidates and extras. A switch can still commit without current clearance, with extras withheld and delivery held. A late guard failure cannot erase an input already decoded.
- **Limits of isolation.** Matching pixels cannot prove ownership. A mistaken reviewer can assign a genuine image to the wrong task. While review lags, old history and even temporary images can remain visible under unchanged clearance. Strict isolation would require withholding history until current ownership is established.

## What the CPU tests measured

**One-frame flash.** In a separate scripted delay test, first correct proposals rose from **0/10** with recovery off to **10/10** with a first visual read after capture 7. Correct active batches rose from **0/40** to **30/40**. The guard held each first batch. A snapshot taken at request time missed the flash. These were two mirrored layouts repeated five times with synthetic background variation. Native model accuracy and latency remain unmeasured.

**100 distinct tasks.** A return counted only when the right profile and cue were present on a blank revisit. A one-frame burst returned **0/100**. With time to confirm, one session returned **9/100** because ten profiles include the control profile. That run exposed a different task’s cue in **380/418** decoder calls despite zero wrong confirmed writes. Twelve independent sessions returned **100/100** within their own windows. They shared no memory.

![Of 100 tasks, zero returned in a burst and nine returned with time to confirm. Across twelve separate sessions all 100 returned.](task-returns.svg)

Eleven groups held nine tasks each and the last held one. Each group revisited its own tasks in reverse order with a fresh Bank per group.
