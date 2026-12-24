# actmem

A memory layer for action-taking agents. It builds memory from records of what
happens in a system of record, such as a user reviewing and saving a data-repair task.

The application calls three functions:

| Function | Called when | Returns |
|---|---|---|
| `record(user, record, note=None, *, index=None, address=None, create=None)` | Something happened | `RecordResult` with a disposition, address when assigned, and candidates when available |
| `recall(user, task)` | The agent is about to act | Ranked memories with addresses, current fields and summaries, indexes, and match reasons |
| `feedback(user, addresses, action, content=None, *, index=None, refresh_key=False)` | The agent or reviewer finished | Nothing |

`action` is `"+1"`, `"downvote"` or `"append"`.

## Quick start

```python
from actmem import IndexInput, InMemoryStore, Memory

memory = Memory(store=InMemoryStore(), llm=my_llm, embed=my_embed)
result = memory.record(
    "metering-ops",
    {"event": "task.saved", "task_id": "1842", "title": "Repair February usage"},
    index=IndexInput(
        exact_keys=("task:1842",),
        references=("incident:INC-729",),
        evidence=({"system": "task_editor", "locator": {"event_id": "evt_7048"}},),
    ),
)
matches = memory.recall("metering-ops", "repair missing February usage")
if result.address:
    memory.feedback(
        "metering-ops", result.address, "append",
        index=IndexInput(signals={"gap": "partial", "destination": "billing"}),
    )
```

See [examples/quickstart.py](examples/quickstart.py) for a runnable version with a stub model.

## Concepts

- **Record**: one thing that happened, passed in as JSON. The library stores the resulting memory and any evidence locators the integration supplies.
- **Memory**: the current fields, summary, standing, and search index for a piece of work. The storage format calls this a container.
- **Address**: a permanent unique id per container. The store saves and loads by it.
- **Index**: the descriptions, aliases, exact keys, references, structured signals, and evidence locators that help retrieve and route work.
- **Fields**: free-form `a = b` facts grouped per distinct thing. Only the agent reads them.
- **Summary**: a short digest rewritten from the fields whenever they change.
- **Standing**: a number moved by votes; it affects ranking.
- **Write model**: the language model that returns the current fields, summary, kind, and status in one response.

## Storage adapter

Implement three methods; the library calls nothing else on the store:

```python
class MyStore:
    def save(self, user: str, address: str, value: str) -> None: ...
    def load(self, user: str, address: str) -> str: ...      # KeyError if missing
    def list(self, user: str) -> list[str]: ...
```

- Each container is one string. Any store that can hold a string works.
- Containers stay in the store. The adapter has no delete method.
- When two writes collide, the last one wins.
- The library reserves `__index__` per user for the index manifest. Matching
  reads that one string and loads only the selected containers. `_load_all()`
  skips `__index__` when rebuilding the manifest.

`record()` loads the manifest once and reuses it for the write. `recall()`
loads the manifest before ranking. A missing manifest is rebuilt from
`list(user)`.

`InMemoryStore` and `JSONFileStore` are included. The file store reads one file
per user. An adapter that fetches addresses independently can do smaller reads.

## Container format

```json
{
  "kind": "case",
  "status": "active",
  "write_count": 1,
  "key": "<output of key()>",
  "standing": 0,
  "summary": "Two loans. Loan A is paid monthly. Loan B is paid off.",
  "fields": {
    "loan A": {"payment": "1200", "status": "open"},
    "loan B": {"payment": "450", "status": "paid off"}
  }
}
```

New containers start as active cases with a write count of zero. The write
model can classify reusable practices as `workflow` and update status as new
evidence arrives. Resolved memories remain searchable and receive a ranking
penalty.

## Key boundary

Key creation, key updates and scoring sit behind one interface:

```python
class KeyBoundary(Protocol):
    def key(self, record, current: str | None = None) -> str: ...
    def score(self, query, key: str) -> float: ...   # higher = closer
```

### Hybrid keys

`Memory(store=..., llm=..., embed=my_embed)` uses `HybridKeys`. The embedding
function takes a list of strings and returns their vectors. To configure the
identifier boost, pass `keys=HybridKeys(embed=my_embed, beta=0.15)`.

Hybrid keys persist a normalized vector of the saved summary and field-group
names, plus any search descriptions supplied by the caller. Scoring embeds the
flattened query once and computes

```text
score = max(0, cosine) + beta × fraction of query IDs found in the key
```

The ID term is zero when either side has no IDs. Different IDs can share one
memory when the semantic score clears the cutoff. An exact ID alone contributes
at most 0.15 by default, and a full score can reach 1.15.

`record` selects the highest score at or above the cutoff and opens a memory
when no candidate qualifies, subject to the write model's decision. The cutoff
applies to the combined score. In the same call that would write the memory,
the model can return `{"skip": true}` for duplicates or events that add no
durable information. `record()` then returns `skipped` without saving a
memory, refreshing its key, or incrementing `write_count`.
`IndexInput` optionally supplies IDs, applicability text, aliases, shared
references, signals, and evidence locators. The application resolves locators
in their source system. Structured recall accepts an `IndexInput`; free-text
recall can use explicit tokens such as `workflow:usage-repair`.

Use `create=False` to require one qualifying candidate with an exact ID or
confirmed signal match, `create=True` to open distinct work, or `address` to
submit a reviewed match. An ordinary feedback append keeps the stored search
key. Pass `refresh_key=True` or a confirmed `index` update to refresh it.
Applications can also supply their own implementation of `KeyBoundary`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `match_cutoff` | `0.72` hybrid, `0.5` custom | Combined-score cutoff for automatic joins. |
| `recall_min_score` | `0.0` | Combined-score floor before recall ranking. |
| `resolved_penalty` | `0.25` | Ranking deduction for resolved memories. |
| `matches_returned` | `3` | How many containers `recall` returns |
| `vote_size` | `1.0` | How far `+1` / `downvote` moves standing |
| `standing_max` | `0.15` | Maximum standing adjustment in either direction. |
| `standing_scale` | `5.0` | Scale of the bounded `tanh(standing / standing_scale)` adjustment. |
| `beta` | `0.15` | Maximum identifier boost. Configure on `HybridKeys`. |
| `write_retries` | `1` | Retries when write model output can't be read; then the container is left unchanged |

```python
from actmem import Memory, Settings

mem = Memory(store=..., llm=..., embed=my_embed, settings=Settings(match_cutoff=0.7))
```

## Write model instructions

`WRITE_INSTRUCTIONS` requests a single structured JSON response. The previous
`FIELDS_INSTRUCTIONS` and `SUMMARY_INSTRUCTIONS` exports remain available.
Your `guidance` is appended under a `USER GUIDANCE` heading.

## Synthetic evaluation

Run `python examples/evaluate.py` for a deterministic replay of overlapping
loans, prepaid workflow edits, and an unrelated bank fee carrying a loan ID.
The report covers routing, write accuracy, instance selection, field drift over
100 writes, and agent votes. Use `--models MODULE` with your own `llm`, `embed`,
and `agent` callables to evaluate model behavior, and `--cutoff` to compare
thresholds against the reported positive and negative scores.

Run `python eval/runner.py --mode=deterministic` for the SRE suite. It replays
a frozen dataset of incident, release, and workflow events and exercises all
six assumptions plus manifest and embedding regressions. Regenerate the fixture
with `python eval/generator.py`.

For a model benchmark, run `python eval/runner.py --mode=live --models MODULE`.
The importable module supplies `llm(prompt)` and `embed(texts)`. It can also
supply `agent(prompt)` for the release-selection and voting checks. The
runner uses `llm` for those checks by default. Pass `--json` for scenario
details and raw calibration scores, `--cutoff` to replay with another cutoff,
or `--byte-ceiling` to change the field-drift storage limit. The recommended
cutoff is the midpoint of the score tails. Treat the recommendation as a
starting point, especially when those tails overlap.

## Not in this build

Keeping raw records, a schema for fields, delete, concurrency guards, merging
or splitting containers, agent framework adapters, cross-user memory,
or conversational memory.
