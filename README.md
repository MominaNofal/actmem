# actmem

A memory layer for action-taking agents. It builds memory from records of what
happens in a system of record, such as a user reviewing and saving a data-repair task.

The application calls three functions:

| Function | Called when | Returns |
|---|---|---|
| `record(user, record, note=None, *, index=None, address=None, create=None)` | Something happened | `RecordResult` with a disposition, address when assigned, and candidates when available |
| `recall(user, task)` | The agent is about to act | Ranked memories with addresses, current fields and summaries, indexes, and match reasons |
| `feedback(user, addresses, action, content=None, *, index=None)` | The agent or reviewer finished | Nothing |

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
- **Write model**: the language model that returns the current fields, summary, kind, and status in one response. It also supplies new semantic descriptions when needed.

## Storage adapter

Implement three methods; the library calls nothing else on the store:

```python
class MyStore:
    def save(self, user: str, address: str, value: str) -> None: ...
    def load(self, user: str, address: str) -> str: ...      # KeyError if missing
    def list(self, user: str) -> list[str]: ...
```

Each container is one JSON string. The library reserves `__index__` per user
for a manifest of keys and ranking metadata. An existing store builds the
manifest on first use. After that, recall ranks the manifest and loads the top
memory bodies. Scoring still scans the manifest. The `JSONFileStore` example
reads one file per user, so reducing adapter I/O requires an addressable store.

The manifest rebuilds after an interrupted commit. The store interface has no
cross-process transaction, and concurrent updates to the same memory retain
last-write-wins semantics. `InMemoryStore` and `JSONFileStore` are included.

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

`SemanticKeys` is the default. The integration supplies exact keys, references,
canonical signal values, and evidence locators through `IndexInput`. The write
model can generate task and applicability descriptions in its structured write.
An integration can also supply the descriptions. Text retrieval uses word
similarity and, when configured, a persisted description vector. Without an
explicit `IndexInput`, recognized identifier fields such as `taskId` and
`txnId` supply exact keys.

`recall` accepts free text or an `IndexInput`. For structured recall, pass exact
keys in `exact_keys` and shared references in `references`. Match reasons include
supporting, missing, and conflicting signals. The integration resolves evidence
locators in the source system.

`record` attaches on a unique exact match or a unique match whose confirmed
signals all agree. A text-only candidate stays pending. With no candidates the
default opens a memory. Use `create=False` to require a match, or `create=True`
to open distinct work when the only matches are non-exact. Conflicting exact
matches stay pending. A pending result returns candidates to the caller, which
can resubmit the record with a reviewed `address`. Record candidates contain
matching metadata. Use recall to retrieve full fields and summaries.

An explicit `feedback(..., "append", index=...)` updates the descriptions, adds
aliases or evidence, or confirms signal values on the same memory address. The
host application is responsible for authorizing this update. The store keeps the
current index. Pass `Memory(keys=...)` to use a custom two-method key boundary
such as `PlaceholderKeys`.

### Hybrid keys

```python
from actmem import HybridKeys, InMemoryStore, Memory

memory = Memory(store=InMemoryStore(), llm=my_llm, keys=HybridKeys(embed=my_embed))
memory.record("ops", {"loan_id": "L-100", "memo": "Working capital"})
memory.recall("ops", "loan:L-100")
```

Hybrid keys embed the saved summary and fields, persist a normalized vector,
and retain identifiers extracted from source records. Scoring embeds the query
once per populated manifest and compares it to stored vectors. A write embeds
the updated body separately. Explicit identifiers take precedence over vector
similarity for routing, and incompatible identifiers keep overlapping memories
separate.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `match_cutoff` | `0.72` hybrid, `0.5` otherwise | Candidate cutoff for semantic keys and join threshold for hybrid and custom keys. |
| `recall_min_score` | `0.0` | Raw score floor for non-exact recall matches. |
| `resolved_penalty` | `0.25` | Ranking deduction for resolved memories. |
| `matches_returned` | `3` | How many containers `recall` returns |
| `vote_size` | `1.0` | How far `+1` / `downvote` moves standing |
| `standing_weight` | `0.05` | Weight applied to standing when ranking (must be ≥ 0) |
| `write_retries` | `1` | Retries when write model output can't be read; then the container is left unchanged |

```python
from actmem import Settings
mem = Memory(store=..., llm=..., settings=Settings(match_cutoff=0.7))
```

## Write model instructions

`WRITE_INSTRUCTIONS` requests a single structured JSON response. The previous
`FIELDS_INSTRUCTIONS` and `SUMMARY_INSTRUCTIONS` exports remain available.
Your `guidance` is appended under a `USER GUIDANCE` heading.

## Not in this build

Keeping raw records, a schema for fields, delete, concurrency guards, merging
or splitting containers, agent framework adapters, cross-user memory,
or conversational memory.
