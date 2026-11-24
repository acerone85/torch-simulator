# Torch simulator: design

The simulator runs the paper's algorithms for Torch, for static Fast-HotStuff and for a
finality-gated baseline, on one protocol core. Section 12 gives the build order and says which
steps are built.

## 1. Principles

1. **The protocol code does no I/O.** A node is a function from an input (a delivered message or
   a fired timer) and the current time to a list of outputs (messages to send, timers to arm,
   notes for the observer). It reads no clock, draws no random numbers and holds no reference to
   the network. This is what lets the same node code run under two drivers (§4): a timed one for
   the experiments and a scripted one that replays the paper's schedules step by step.
2. **The code follows the paper.** One module per algorithm, one function per rule, each with a
   comment naming the algorithm line or definition it implements. Where the paper leaves
   something open, the choice is listed in §10 and is a candidate clarification for the text.
3. **One core, one overlay, two parameters.** Torch, static FHS and the gated baseline run the
   same state machine. The baseline differs from Torch in a single predicate (§6).
4. **Deterministic.** A run is a function of its config and seed. Same inputs give a
   byte-identical trace.

## 2. Layout

```
torchsim/
  types.py        Block, QC, AggQC, Vote, NewView, Propose; frozen dataclasses
  chain.py        block tree: parent, height, epoch tags (Def. 1), qc-link, ancestor lookup
  fhs.py          Algorithm 1: Instance (state machine) and Aggregator
  torch.py        Algorithm 2 (overlay) and Algorithm 3 (SafeProposal, TryFinalise)
  gamma.py        Γ and leader schedules (Def. 2)
  rules.py        Rules: M and the payload policy
  pacemaker.py    timer policy and ArmTimer behind the synchroniser interface
  sync.py         quorum-gated IntentSynchroniser (view-change intents, echo, slow attempt timer)
  node.py         Node = overlay + aggregator; handle(now, input) -> outputs
  sim/
    engine.py     event queue, clock and timers (timed driver)
    network.py    delay models, GST, proposal dissemination, message accounting hook
    wan.py        8-region AWS CloudPing WAN delay matrix with CRN jitter
    accounting.py SizeModel and MessageAccountant (Propose/Disseminate/Vote/NewView/Intent, peaks)
    scheduler.py  ScheduledNetwork (GST, predicate hold/delay, Invariant 5) & burst rules
    script.py     scripted driver for the replays (honest + Byzantine inject helpers)
    faults.py     behaviours wrapped around an honest node, the failed view among them
    byzantine.py  SilentFault, TargetedFault, worst-case/random/collector-locked placement
    b3.py         B3(W) lookahead-gated fixed-boundary baseline on the shared FHS core
    crn.py        common random numbers: keyed hashes for failed views and link delays (§5)
    workload.py   arrivals, payload construction
    observer.py   trace records, online invariant checks and liveness watchdog
    traces.py     full blocks/handoffs tables, post-hoc submit-to-final latency, CSV/JSON persistence
    stats.py      bootstrap median CIs and analytic reference formulas
    sweep_config.py TOML sweep specification loader and validator
    sweep.py      parallel ProcessPoolExecutor sweep runner and aggregator
  run.py          one run from a config and a seed
experiments/      TOML configs (E1, E2, E3a, E5), E3b/E4/E7/E8 runners, pgfplots figure builders
figures/          generated summary CSVs and LNCS pgfplots/booktabs .tex tables & figures
README.md         standalone artifact guide and rule-to-function correspondence table
tests/
  unit/           tag rules, QC order, SafeProposal, TryFinalise
  replay/         Fig. 1(a), App. A prefix + Fig. 1(b), Fig. 1(c), a late second attempt
  timed/          happy paths, Torch with minlen = ∞ against B0, hash seeds, timers
  property/       random schedules with the invariants on
```

The simulator, trace writers, and analysis scripts use the Python 3.12+ standard library only
(zero third-party runtime dependencies). Tooling: `uv` lockfile, `pytest`, `hypothesis`,
strict `mypy` in the test target.

## 3. Protocol core

### Types
- `Block`: view, proposer, justification, payload, and the claimed tags `tgt` and `estart`. The
  tags are claimed by the proposer and checked by every voter against rules (1)–(3) of Def. 1,
  as in the paper. Height and source epoch are derived from the parent when the block is
  admitted to a node's tree.
- `QC`: digest, view, signer set. `AggQC`: view and the NewViews it aggregates, so that the
  constituent QCs are retained and `qc(j)` is their ⪯-maximum.
- Digests are 64-bit hashes of block content, computed with `hashlib` (never Python's `hash`).
- Signatures are symbolic: a vote or NewView names its signer. Receivers do run verification:
  signer in the committee read from the right snapshot, quorum size, NewViews of an AggQC all
  for the preceding view. These checks are the aggregator's rules, so they are run and not
  assumed. Results are memoised, since verification is a pure function of the certificate and
  the committee.

### Block tree (`chain.py`)
Each node keeps its own tree and knows only the blocks it has received. The tree provides
`parent`, `height`, the tags, `B →qc B'`, and "ancestor of B at height h" (for truncation and
for the snapshot). An event that refers to a block the node does not hold is parked and
replayed when the block and its ancestry arrive. This covers the block of every QC inside an
AggQC. In timed runs the network's dissemination (§5) guarantees that the blocks arrive; in
the replays the scripted driver supplies them (§4). Parks are counted in the trace.

### FHS (`fhs.py`)
`Instance` holds `highQC`, `curView`, `lastVoted`, `lastFinalised` and the set of views it has
proposed in. It has two entry points, `on_event(now, ev)` and `on_timeout(view)`, which are the
two top-level rules of Algorithm 1's state machine. It is parameterised, as the paper says, by
`SafeProposal`, `TryFinalise` and `Leader`. The order ⪯ is the tree's `qc_key`, which is the
view order when there is one epoch.

`Aggregator` holds vote buckets keyed by digest and NewView buckets keyed by (epoch, view). It
forwards `Update(qc)` for every valid NewView, forms a QC at the quorum-th vote, and forms an
AggQC at the quorum-th NewView for view v when its node leads v+1.

The instance does not own its timer. On entering a view it emits `EnteredView(epoch, v, timeout)`; the
pacemaker (§7) decides the duration; the driver later calls `on_timeout(v)`, which acts only
if `curView` is still v. This keeps "the timer of curView expires" literal and keeps the timer
policy in one replaceable place.

### Torch (`torch.py`)
`Overlay.route(ev)` is Algorithm 2 line by line: activation, the stop condition, the
source-epoch discard, delivery, the membership filter on outputs, and vote routing with boundary
fanout. Votes for an attempt are buffered at incoming members before their instance exists.
`safe_proposal` and `try_finalise` are Algorithm 3, the second with truncation at the snapshot.
The lexicographic order on (source epoch, view) is one function used everywhere a greatest QC
is selected.

### Rules (`rules.py`)
One frozen dataclass carries every protocol parameter. The defaults are the paper's.

| Field | Default | Other values | Used by |
|---|---|---|---|
| `minlen` | M | ∞ | B0 as a cross-check (§6) |
| `payload_above_snapshot` | true | false | B1 (§6) |

Milestones M1 to M5 need no other switch. The single-collector variant (T-1c) and the App. B
ablations are M6 work; each switch is added there together with the replay that exercises it,
so that no rule function carries a branch nothing runs.

### Γ (`gamma.py`)
Two implementations of Def. 2. `TableGamma` maps a snapshot block, named by its view, to a
committee, for the replays, where the two fork branches may select different committees.
`PoolGamma` serves the experiments: Γ(ρ, e) = pool[e mod 2], defined when ρ contains the
snapshot of e−1 (§8). The leader schedule is round-robin over the sorted committee,
`Leader_e(v) = C_e[(v−1) mod n]`, which is the schedule of Fig. 1 and App. A.

## 4. Two drivers

### Timed driver (experiments)
A single priority queue of `(time, sequence number, node, input)`. The sequence number breaks
ties, so the order of simultaneous events is fixed. The loop pops an input, calls
`node.handle`, and hands the outputs to the network, which schedules deliveries, and to the
observer. A message a node sends to itself is delivered at once. The driver holds one
pacemaker per node. For each view a node enters, it sets a timer for the pacemaker's duration;
the timer of a view the node has left does nothing.

### Scripted driver (replays)
This driver has neither a clock nor delays. Every sent message waits in a pool until the script
releases it, and timers fire only when the script says so. Where a schedule says only that
validators reach a view by timing out, the script fires a node's timers view after view until
the node is there. The paper's schedules are stated in
the same way: all of them are before GST, and Fig. 1(c) also constrains a timer ("keep its
timer from advancing past view 27 before Q14 arrives").

The tables do not list every delivery, however. Their last column gives the voters of each
block and the collector of the votes, and everything unlisted is delayed. A voter needs the
block and its ancestry, an incoming member needs the attempt before it can count votes for it,
and a node needs the block of every QC it is asked to compare. The driver therefore has one
rule of its own. Before it releases a message to a node, it releases to that node, in chain
order, the pooled proposal of every block the message refers to that the node lacks: the
ancestors of a proposed block, and the blocks of the QCs the message carries. If a proposal
released in this way draws a vote, the vote stays in the pool. The driver records each such
release, and every replay asserts the list, so the deliveries a replay adds to the paper's
table are stated and checked. Run (a) adds none. Run (b) adds five to voters of the old
committee, given in §10; runs (b) and (c) add the chain below an attempt to each incoming
member with the votes for the attempt, and the blocks of epoch 3 to the old members with the
last proposal.

One schedule is not from the paper. `test_discard.py` is run (c) with the first attempt
reaching the whole incoming committee: epoch 3 builds on it, the old committee retries, and
its second attempt is certified late. It is the only replay in which the source-epoch discard
of Algorithm 2 decides the outcome. Without the rule the leader of the next view of epoch 3
proposes on the late attempt, nobody votes, and the view is lost.

The script never constructs an honest node's block or vote. The node code produces them; the
script names them and asserts on them. One row of a schedule table becomes one block of the
script:

```python
b14 = s.proposed("B14", view=26, by=V[1])           # App. A.3, row v26: found, not constructed
assert b14.justif == s.qc(V[1], b13r.digest)        # on Q13', which V1 formed
assert (b14.tgt, b14.estart) == (3, 10)             # a transition attempt
s.deliver_proposal(b14.digest, to=V)
s.deliver_votes(b14.digest, frm=V, to=N)            # boundary fanout
```

Each replay ends with a table of expectations taken from the figure: every certified block
with its height, view and tags; who finalised what and at which step; which instances
activated and completed. Negative facts are asserted as well ("N3 refuses to vote for B16").
Every validator in Fig. 1 and App. A is honest, so the script builds no message itself.

**Starting point.** Fig. 1 starts at B10, the first block of epoch 2, proposed at view 20. The
simulator generalises the genesis block to an *anchor*: a block certified by convention with
any height, view and tags. For Fig. 1 the anchor is the attempt from epoch 1 (height 9, view
19, target epoch 2). Three things make it usable:

- The anchor fixes the committee and leader schedule of its target epoch, as genesis does for
  epoch 0. For Fig. 1 this supplies C_2, which the paper reads from a snapshot below B10.
- The anchor is the root of every tree. Its ancestors are final by convention, and a
  truncation target below it leaves `lastFinalised` unchanged.
- Every run starts by routing the anchor's QC as an event at each node. Algorithm 2 then
  activates the instance and Algorithm 1 makes the leader of the next view propose, so B10
  appears at view 20 and is produced by the node code. A timed run starts from genesis in the
  same way.

## 5. Network

- **Delay model.** `sample(src, dst, size)` returns a one-way delay. Two implementations: a
  constant δ (tests, and results stated in views) and a region matrix with jitter, calibrated
  from a public latency dataset.
- **GST.** Before GST the scheduler may hold any message. At GST everything held is released,
  and from then on the network asserts that every message between honest nodes is delivered
  within δ. Messages between honest nodes are never dropped.
- **Scheduler.** An ordered list of rules, each a predicate on (message, sender, recipient, time)
  and an action: deliver after a delay, or hold until a time. The network never discards a
  message, so its guarantee after GST has no exception.
- **Failed views.** View v fails if a keyed hash of (seed, v) falls below p. The failure is a
  behaviour of the leader (`faults.py`) and not of the network: the wrapper discards the
  leader's outputs before they are sent, counted or delivered to the leader itself. There are
  two forms. Under `mute` the leader's proposal for v and its NewView for v are discarded, so
  a QC that only this leader holds is not reported in that view. Under `withhold` only the
  proposal is discarded, and the leader's NewView still reports the QC. The form decides how
  often an epoch stretches. Suppose the view after the snapshot S fails. Under `withhold`,
  QC(S) survives and the next block is a churn block above S, which Torch fills and B1 leaves
  empty. Under `mute`, QC(S) is lost with the view, the snapshot height is proposed again, and
  the first two good views give an attempt with no stretch. The failed-view
  experiment depends on this choice (§11).
- **Proposal dissemination.** A proposal is sent to every node, members or not. If a proposal
  reaches an honest node without having been sent to everyone (a Byzantine leader), the network
  forwards it to the rest. This implements the paper's assumption and costs nothing in honest
  runs.
- **Accounting.** Messages are counted at send, by type and by whether they belong to a
  transition attempt. A proposal sent to a node outside the block's source committee has its
  own type, `Disseminate`. The overhead experiment reports committee traffic per view (proposals, votes, NewViews)
  and gives dissemination once, separately: it depends on how many validators follow the
  chain, which is a property of the run and not of the protocol. Bytes come from a size model
  (signature, signer bitmap, digest, payload) with its constants in the config. Messages
  are reported first and bytes second.

**Common random numbers.** Failed views are drawn from keyed hashes of `(seed, "view", view)`,
so Torch, B0 and B1 under the same seed experience identical view failures. Link delays are
drawn from keyed hashes of `(seed, purpose, src, dst, per-link send counter)` rather than one
shared generator; per-link sequences stay paired while protocols send matching message counts
on a link and diverge only where handoff traffic differs. This removes most of the
between-protocol variance from the comparisons.

## 6. The three protocols

- **T (Torch):** `Rules()` as in the paper.
- **B0 (static FHS):** `fhs.Instance` driven directly, with no overlay, one committee, and the
  view order on QCs. A differential test checks that Torch with `minlen = ∞`, on a universe of
  one pool, produces the same trace as B0 under the same seed. This is the cheapest strong
  check that the overlay leaves FHS unchanged within an epoch.
- **B1 (finality-gated drain, best form):** Torch's rules with `payload_above_snapshot = false`
  and L = M.

The last point needs an argument. In its best form the drain
puts the boundary block B_H at height s+L−2, has the old committee propose empty blocks above
it, and lets the new committee start on a proof that B_H is final. The earliest such proof is a
QC for an empty block that extends its parent at the consecutive view, at height s+L−1 or
above, delivered to every incoming member. That is the condition under which Torch's attempt is
certified, at the same heights when L = M. Torch and B1 then differ only in whether the
blocks above the snapshot carry payload, which is the cost of gating on finality and nothing
else. B1 inherits fanout, the old committee's retry and the new committee's recovery, so no
failure mode is charged to the baseline that Torch avoids by other means. Truncation has no
effect on B1, since nothing above B_H carries payload.

A reader may object that the baseline is Torch with the payload removed. That is the point:
the baseline takes its most favourable form. The M2 completion test checks the form: one
payload-free view per handoff when no view fails, and the first block of the new epoch at view
v+2.

## 7. Pacemaker

The interface is the one the paper's Appendix D states: the instance performs QC-driven catch-up itself
(Algorithm 1's common handler), and the pacemaker only chooses timer durations.

- **Default (adopted at M3):** `IntentSynchroniser` (`sync.py`), implementing quorum-gated
  view-change intents per committee:
  - A member holding view v of epoch e for τ·β^k (capped at `cap`, reset to k = 0 on
    certificate-driven entry or voting on a valid proposal) sends `Intent(e, v + 1)` to every
    member of C_e. After voting for a transition attempt the timer runs for `slow = 3τ`
    (so the old committee gives the incoming committee room to complete its handoff without
    spurious retries).
  - A member calls the instance's `on_timeout` only when it holds intents for ≥ w from a
    quorum (2f + 1) of C_e with w > curView[e], stepping up to w.
  - Upon seeing f + 1 intents for ≥ w above curView[e] and its own last sent intent, a member
    immediately echoes `Intent(e, w)` to C_e. Intents arriving before I[e] activates are
    buffered and applied on activation.
- **Alternative (unsynchronised baseline, kept for tests):** `BackoffPacemaker(τ, β = 2, cap)`
  with private timers (`sync="backoff"`). Tested at M3: private exponential backoff without a
  quorum gate permanently livelocks under p = 0.2 (29/30 seeds in Torch `withhold` at n = 4,
  9/10 in static FHS B0 at n = 16) once view-separated subsets both hit `cap`. The intent
  synchroniser eliminates view drift and passes 1 000 consecutive handoffs across B0, B1 and
  Torch under both failure forms and jitter.

## 8. Workload

- **Arrivals without transaction objects.** Transactions arrive at a constant rate λ, so
  transaction k is submitted at time k/λ. A block stores the number of transactions it
  carries, and the tree derives `cum`, the number on the chain up to the block. A block
  proposed at time t on parent P takes
  `min(c, arrived(t) − cum(P))` transactions. This is a FIFO mempool shared by all leaders,
  modelled exactly and at no cost per transaction: a block on another branch computes its
  payload from its own parent, so the payload of an orphaned block returns to the queue by
  construction. Submit-to-final latency is computed afterwards from the block table. The
  assumption is that every leader sees every submitted transaction; an optional lag parameter
  relaxes it, and it is the same for all protocols.
- **Operating points.** A failed view carries no block and lasts a timeout, so capacity falls
  as p rises, and a load fixed against the fault-free view time would put the light point over
  capacity at the larger p. Load is therefore set against measured capacity. Within an
  experiment, the light point is one λ: 0.3 of B0's finalised payload rate at saturation at the
  largest p the experiment uses. It is the same for every p and every protocol; with no failed
  views it is 0.3·c per view. At saturation the queue grows without bound and
  submit-to-final latency has no steady value, so saturated runs report finalised payload only.
  λ is a number in the config, so another point costs a run
  and no code.
- **Committee change.** The universe is two pools of n validators, and the committee of epoch e
  is pool[e mod 2], available once the chain contains the snapshot of e−1. Every boundary is
  then a 100 % disjoint rotation. Def. 2 asks only that Γ be defined
  from the snapshot onwards and be stable under extension; the replays cover the case where
  two branches select different committees. Rotation latency is measured from the snapshot to
  activation. Every validator in the universe runs the overlay, member or not, as the paper
  requires, so n = 256 means 512 nodes.

## 9. Observer, traces and invariants

The observer sees every output of every node and every send. Sweep runs write CSV tables
(`runs.csv`, `summary.csv`, plus boundary-profile and overhead CSVs where applicable) and a
`metadata.json` record with the config, seed count and git SHA.

| Table | One row per | Main columns |
|---|---|---|
| `blocks` | block proposed | height, view, proposer, tags, kind (churn, attempt, first, drain), payload size, cumulative transactions, times proposed / first certified / final, on the final chain |
| `handoffs` | epoch boundary | snapshot, attempts, view w of the certified attempt, surviving stretch blocks k, payload-free views, activation and completion times |
| `messages` | (view, type) | count, bytes, attempt or ordinary, peak inbound per node |

There is no transaction table; latencies follow from `blocks` and λ.

**When is a block final?** A block is final at a node when the node's `lastFinalised` covers
it. The trace records the time this first holds at any honest validator and the time it holds
at all honest members of the committee then in charge. The first is the reported value, with
the proposal view that completes the witness as its measure in views.

**Invariants, checked while the run proceeds; a violation stops the run and dumps the trace:**
1. the blocks finalised by honest nodes are pairwise chain-comparable;
2. all certified attempts from an epoch extend the same snapshot block, and all honest instances of an epoch run with the same committee;
3. at most one block is certified per (source epoch, view);
4. `curView[e] ≥ view(highQC_e) + 1` at every honest active instance (Lemma 7 in the paper's Appendix D);
5. after GST, honest-to-honest delivery within δ (a check on the simulator itself).

The checker (`observer.Invariants`) keeps its own block tree from the proposals it observes;
for invariants 2 and 4 it reads the state of the honest nodes, below any fault wrapper. It is
on in every timed test. Unit tests show that each fabricated violation stops the run, so a
clean run means something. Invariant 5 waits for the adversarial scheduler: the constant and
jitter delay models cannot exceed δ. Two notes from the M2 soak (384 random schedules, both
forms, p up to 0.5, M ∈ {3, 4}, Torch and B1): no violation; and removing epoch locking still
violates nothing on *honest* random schedules, which is the expected division of labour — the
replays catch rule removals (the M1 ablation table), the invariants guard the timed runs.

**Liveness watchdog:** after GST, a handoff that has not completed within a configured
number of views is reported as a stall, with the trace from the snapshot onwards.

## 10. Points the paper leaves to the implementation

Each is a place where the simulator must choose. The choices are recorded so that the paper can
adopt or correct them.

| Point | Choice |
|---|---|
| Timer arming, duration and backoff reset | the pacemaker of §7 |
| The old instance's timer after its attempt | τ above 7δ, or every clean handoff contains an old-committee recovery (§7) |
| An event whose QC refers to a block the node does not hold | park until the block arrives (§3) |
| Reliable dissemination of proposals | network-level forwarding (§5) |
| Proposal deliveries the App. A tables do not list. The tables say that unlisted deliveries are delayed, while the model assumes that a proposal reaches every chain follower | released by the scripted driver when a later message needs the block, recorded, and asserted by each replay (§4). The paper should say that a listed delivery comes with the blocks it refers to |
| Fork schedule, rows v29, v31, v33: a voter receives an AggQC carrying a QC whose block no row sends it (B11′ to V1, B12 to V3, B12′ to V1). A QC is a digest, a view and signatures: its committee is read on its block's branch and its rank starts with its block's source epoch, so it can be neither verified nor ranked without the block | the three blocks are delivered with the proposals that need them. None changes the recipient's highQC or draws a vote |
| Handoff schedule of Fig. 1(b), row v34: V3 votes for B15 and has been sent neither B13 nor B14. It needs them to check B15's tags and to find C_3, where the vote goes | both are delivered with B15. V3 first reaches view 34 by timing out, so B14 has the three voters of its row |
| The incoming committee named by the rival snapshot B12′ in Fig. 1(b), which App. A.1 leaves open | replayed under both choices, a third committee of four validators and C_3 again. The run is the same: the attempts on that branch get one vote each and no QC |
| A schedule in which the source-epoch discard of Algorithm 2 decides the outcome; in the paper's three it fires once, in run (b), without effect | `test_discard.py` (§4) |
| Bucketing of NewViews for an AggQC | by (target epoch of the carried QC, view) |
| The leader's own vote and NewView | sent to itself and counted, as in the App. A tables |
| The run's starting point | an anchor block, generalising genesis (§4) |
| The source epoch of the genesis block, which rule (2) of Def. 1 needs for its child | 0, so that epoch 0 starts at height 0 |
| That a proposal for view v comes from the leader of v, which Algorithm 1 does not state | a node drops a proposal whose proposer is not the leader of its view in the committee of the block's source epoch |
| The first proposal of a run | the genesis or anchor QC is delivered as an event; Algorithm 2 line 1 leaves the first leader without one |
| Votes for an attempt arriving before the block | buffered by digest; counted once the block and its committee are known |
| What a failed view is | `mute` or `withhold` (§5) |
| Which NewViews a `mute` failure hides | those of the failed views the leader proposed in. The wrapper learns that the node led v from the proposal it discards. A leader that never proposed in v formed no QC in v, since forming or receiving one makes it propose, so its NewView hides nothing and passes |
| The committee and leader schedule of an instance | read once, at activation, on the branch of the activating event, as the paper's paragraph on event routing says; every certified attempt of an epoch extends the same snapshot, so the branches agree. Each replay asserts that all nodes took the same committee, and invariant 2 of §9 covers the timed runs |
| The validator's finalised block, given one `lastFinalised` per instance | the highest over its instances |

## 11. Decisions

1. **B1 is Torch with empty blocks above the snapshot (§6).**
2. **Finality time (§9)** is reported for the first honest validator.
3. **The form of a failed view (§5).** Both forms are run and both curves are drawn.
   Under `mute`, Torch's gain over B1 should stay near one block per handoff at every p; under
   `withhold` it should grow with p. The pair says when stretching pays (views lost to delay)
   and when it does not (views lost to a crashed leader).
4. **Figures.** The analysis writes small summary CSVs, and the paper draws them with
   pgfplots, so the fonts match and the paper's build needs no Python.

5. **WAN latency dataset (adopted at M4).** Published 8-region AWS CloudPing inter-region RTT
   matrix (`wan.py`: `us-east-1`, `us-west-2`, `eu-west-1`, `eu-central-1`, `ap-northeast-1`,
   `ap-southeast-1`, `ap-south-1`, `sa-east-1`, 1 ms intra-region, ±10 % CRN jitter), with
   alternating pools mapped identically across regions via `pool_size`.

## 12. Build order

Each step has a completion test and starts when the previous one passes.

| Step | Content | Done when | Built |
|---|---|---|---|
| M1.1 | `types`, `chain`, `rules`, tag rules | unit tests reproduce the tags of every block in Fig. 1(a)–(c) | yes |
| M1.2 | `fhs`, scripted driver | a hand-written static FHS schedule replays, including one AggQC recovery | yes |
| M1.3 | `torch`, `TableGamma` | Fig. 1(a) replays exactly | yes |
| M1.4 | remaining replays | App. A prefix with Fig. 1(b), and Fig. 1(c), replay exactly; a schedule in which the source-epoch discard decides the outcome replays, and fails with the rule removed | yes |
| M1.5 | timed driver, network with constant δ, pacemaker, workload | on the happy path a block is final two views after its proposal, and B0 finalises one block per view; Torch with `minlen = ∞` matches B0; two runs with different `PYTHONHASHSEED` give identical traces; one n = 256 run is timed | yes |
| M2 | B1 policy, faults, observer, invariants, `PoolGamma` | invariants hold on random schedules at n = 4 with M = 3 and M = 4; B1 shows one payload-free view per handoff | yes |
| M3 | watchdog, intent synchroniser, AggQC reconsideration, liveness tests | after GST, 1 000 consecutive handoffs with disjoint rotation all complete within a bounded number of views, with p = 0 and with p = 0.2 | yes |
| M4 | region delay model, message/byte accounting, traces/latency, sweep runner, E1/E2/E3(a)/E5 configs | the measurements agree with the analytic predictions (2,895 runs across E1, E2, E3(a), E5 verified) | yes |
| M5 | figure scripts, pgfplots/booktabs tables, E6 derivations, Makefile targets, standalone README | every figure and table regenerates with `make figures` / `make experiments`; zero external repo references | yes |
| M6 | `scheduler.py` (GST + Invariant 5) & E3(b), `byzantine.py` & E4 (`T-1c`), `Rules` ablation switches, custom schedules, App. B replays (a)–(g) | E3(b), E4, and all 7 App. B ablation replays + intact-Torch controls pass | yes |

The n = 256 timing at M1.5: 200 views of Torch with M = 10, which is 512 nodes and 20
handoffs, take 1.6·10⁶ inputs and 4.5 s; 200 views of B0 take 1.5·10⁵ inputs and 0.9 s. The
votes for an attempt dominate, n² per handoff. Nothing needs optimising yet.
