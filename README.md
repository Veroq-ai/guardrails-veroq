# guardrails-veroq

VeroQ fact-check validator for [Guardrails AI](https://www.guardrailsai.com/). Verifies LLM output against real-world evidence by extracting claims and checking each one via the [VeroQ](https://veroq.ai) verification API.

## Installation

```bash
pip install guardrails-veroq
```

## Quick start

```python
import guardrails as gd
from guardrails_veroq import VeroqFactCheck

guard = gd.Guard().use(VeroqFactCheck(min_confidence=0.7))

result = guard.validate(
    "NVIDIA reported $22.1 billion in Q4 2024 revenue, a 22% increase year-over-year."
)

if result.validation_passed:
    print("Output is factually accurate")
else:
    print("Issues found:", result.error)
```

## Configuration

| Parameter | Type | Default | Description |
|---|---|---|---|
| `min_confidence` | float | 0.6 | Minimum trust score to pass (0.0-1.0) |
| `block_on_contradiction` | bool | True | Fail when any claim is contradicted |
| `max_claims` | int | 5 | Max claims to extract and verify (1-10) |
| `source` | str | None | LLM source identifier (e.g. "gpt-5.4") |
| `source_type` | str | None | Document type: "llm", "pdf", "transcript", "filing", "article", "report" |
| `api_key` | str | None | VeroQ API key (falls back to `VEROQ_API_KEY` env var) |
| `on_fail` | callable | None | Guardrails on-fail action |

## How it works

1. Text is sent to VeroQ's `verify_output` endpoint
2. VeroQ extracts factual claims from the text
3. Each claim is verified against real-world evidence
4. The validator returns `PassResult` if:
   - Overall trust score >= `min_confidence`
   - No contradictions found (when `block_on_contradiction=True`)
5. Otherwise returns `FailResult` with:
   - List of contradicted claims with corrections
   - Error spans marking contradicted regions in the text
   - A corrected version of the text as `fix_value`

## Examples

### Strict mode (block any contradiction)

```python
guard = gd.Guard().use(
    VeroqFactCheck(
        min_confidence=0.8,
        block_on_contradiction=True,
        max_claims=10,
    )
)
```

### Lenient mode (only check overall confidence)

```python
guard = gd.Guard().use(
    VeroqFactCheck(
        min_confidence=0.5,
        block_on_contradiction=False,
    )
)
```

### With metadata overrides

```python
result = guard.validate(
    "Tesla delivered 1.8M vehicles in 2024.",
    metadata={"source": "gpt-5.4", "source_type": "article"},
)
```

### Using with Guard as a wrapper

```python
import openai
import guardrails as gd
from guardrails_veroq import VeroqFactCheck

guard = gd.Guard().use(VeroqFactCheck())

client = openai.OpenAI()
response = client.chat.completions.create(
    model="gpt-5.4",
    messages=[{"role": "user", "content": "What were Apple's Q1 2025 earnings?"}],
)

result = guard.validate(response.choices[0].message.content)

if result.validation_passed:
    print(result.validated_output)
else:
    print("Factual issues detected:")
    print(result.error)
```

## API key

Get a free API key at [veroq.ai/settings](https://veroq.ai/settings). Set it as an environment variable:

```bash
export VEROQ_API_KEY=your_key_here
```

Or pass it directly:

```python
guard = gd.Guard().use(VeroqFactCheck(api_key="your_key_here"))
```

## Links

- [VeroQ documentation](https://veroq.ai/docs)
- [Guardrails AI documentation](https://docs.guardrailsai.com/)
- [VeroQ Python SDK](https://pypi.org/project/veroq/)
