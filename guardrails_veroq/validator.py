"""
VeroQ Fact-Check validator for Guardrails AI.

Verifies LLM output by extracting claims and checking each one against
real-world evidence via VeroQ's verify_output API.

Usage with Guardrails AI::

    import guardrails as gd
    from guardrails_veroq import VeroqFactCheck

    guard = gd.Guard().use(VeroqFactCheck(min_confidence=0.7))
    result = guard.validate("NVIDIA reported $22B in Q4 2024 revenue.")
"""

import os
from typing import Any, Callable, Dict, List, Optional

from guardrails.validator_base import (
    ErrorSpan,
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)


@register_validator(name="veroq/fact_check", data_type="string")
class VeroqFactCheck(Validator):
    """Validates that LLM output is factually accurate using VeroQ verification.

    Extracts claims from the text, verifies each against real-world evidence,
    and fails if the trust score is below threshold or contradictions are found.

    **Key Properties**

    | Property                      | Description               |
    | ----------------------------- | ------------------------- |
    | Name for `format` attribute   | `veroq/fact_check`        |
    | Supported data types          | `string`                  |
    | Programmatic fix              | Corrected text            |

    Args:
        min_confidence: Minimum overall trust score to pass (0.0-1.0).
            Defaults to 0.6.
        block_on_contradiction: If True, fail when any claim is contradicted,
            regardless of the overall trust score. Defaults to True.
        max_claims: Maximum number of claims to extract and verify (1-10).
            Defaults to 5.
        source: Optional source identifier for the LLM that produced the text
            (e.g., "gpt-5.4", "claude-sonnet-4.6").
        source_type: Optional document type. One of "llm", "pdf", "transcript",
            "filing", "article", "report". Defaults to "llm".
        api_key: VeroQ API key. Falls back to VEROQ_API_KEY env var.
        on_fail: Guardrails on-fail action. Defaults to None (noop).
    """

    def __init__(
        self,
        min_confidence: float = 0.6,
        block_on_contradiction: bool = True,
        max_claims: int = 5,
        source: Optional[str] = None,
        source_type: Optional[str] = None,
        api_key: Optional[str] = None,
        on_fail: Optional[Callable[..., Any]] = None,
        **kwargs,
    ):
        super().__init__(
            on_fail=on_fail,
            min_confidence=min_confidence,
            block_on_contradiction=block_on_contradiction,
            max_claims=max_claims,
            **kwargs,
        )
        self._min_confidence = float(min_confidence)
        self._block_on_contradiction = block_on_contradiction
        self._max_claims = max(1, min(10, int(max_claims)))
        self._source = source
        self._source_type = source_type
        self._api_key = api_key or os.environ.get("VEROQ_API_KEY")

        if not 0.0 <= self._min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0.0 and 1.0")

        if not self._api_key:
            raise ValueError(
                "VeroQ API key is required. "
                "Provide it via 'api_key' parameter or set the VEROQ_API_KEY "
                "environment variable. Get a free key at https://veroq.ai/settings"
            )

    def validate(self, value: Any, metadata: Dict[str, Any] = {}) -> ValidationResult:
        """Validate that LLM output is factually accurate.

        Calls VeroQ's verify_output endpoint to extract and fact-check claims.
        Returns PassResult if the text meets the confidence threshold and has
        no contradictions (when block_on_contradiction is True). Returns
        FailResult with contradicted claims, corrections, and a fixed version
        of the text.

        Args:
            value: The LLM output text to verify.
            metadata: Optional metadata dict. Supports 'source' and
                'source_type' overrides.

        Returns:
            PassResult or FailResult with verification details.
        """
        if not isinstance(value, str):
            return FailResult(
                error_message="Input must be a string.",
                metadata={"error_type": "invalid_input"},
            )

        stripped = value.strip()
        if not stripped:
            return FailResult(
                error_message="Input cannot be empty.",
                metadata={"error_type": "empty_input"},
            )

        if len(stripped) < 20:
            # Too short to extract verifiable claims -- pass through
            return PassResult(
                metadata={
                    "info": "Text too short to extract verifiable claims.",
                    "overall_confidence": 1.0,
                    "claims_extracted": 0,
                },
            )

        # Allow metadata overrides for source and source_type
        source = metadata.get("source", self._source)
        source_type = metadata.get("source_type", self._source_type)

        try:
            result = self._call_veroq(stripped, source, source_type)
        except Exception as exc:
            return FailResult(
                error_message="VeroQ API error: {}".format(str(exc)),
                metadata={"error_type": "api_error"},
            )

        overall_confidence = result.get("overall_confidence", 0)
        overall_verdict = result.get("overall_verdict", "unknown")
        claims = result.get("claims", [])
        claims_extracted = result.get("claims_extracted", 0)
        claims_contradicted = result.get("claims_contradicted", 0)
        summary = result.get("summary", "")

        # Build result metadata
        result_metadata = {
            "overall_confidence": overall_confidence,
            "overall_verdict": overall_verdict,
            "claims_extracted": claims_extracted,
            "claims_contradicted": claims_contradicted,
            "summary": summary,
        }

        # Determine pass/fail
        confidence_ok = overall_confidence >= self._min_confidence
        no_contradictions = claims_contradicted == 0

        if self._block_on_contradiction:
            passed = confidence_ok and no_contradictions
        else:
            passed = confidence_ok

        if passed:
            return PassResult(metadata=result_metadata)

        # Build failure details
        contradicted = [c for c in claims if c.get("verdict") == "contradicted"]

        error_parts = []
        if not confidence_ok:
            error_parts.append(
                "Trust score {:.0%} is below threshold {:.0%}.".format(
                    overall_confidence, self._min_confidence
                )
            )

        if contradicted:
            error_parts.append(
                "{} of {} claims contradicted:".format(
                    len(contradicted), claims_extracted
                )
            )
            for claim in contradicted:
                claim_text = claim.get("text", "")
                correction = claim.get("correction", "")
                confidence = claim.get("confidence", 0)
                evidence = claim.get("evidence", "")
                line = '  - "{}"'.format(claim_text[:120])
                if correction:
                    line += ' -> Correction: "{}"'.format(correction[:200])
                if evidence:
                    line += " (evidence: {})".format(evidence[:150])
                line += " [confidence: {:.0%}]".format(confidence)
                error_parts.append(line)

        error_message = "\n".join(error_parts)

        # Build error spans for contradicted claims found in the original text
        error_spans = self._build_error_spans(value, contradicted)

        # Build fix_value: original text with contradictions replaced by corrections
        fix_value = self._build_corrected_text(value, contradicted)

        return FailResult(
            error_message=error_message,
            fix_value=fix_value,
            error_spans=error_spans,
            metadata=result_metadata,
        )

    def _call_veroq(
        self,
        text: str,
        source: Optional[str],
        source_type: Optional[str],
    ) -> Dict[str, Any]:
        """Call VeroQ verify_output via the Python SDK.

        Uses the veroq client library to avoid reimplementing HTTP logic,
        demo-key fallback, and retry behavior.
        """
        from veroq import VeroqClient

        client = VeroqClient(api_key=self._api_key)
        return client.verify_output(
            text=text,
            source=source,
            max_claims=self._max_claims,
            source_type=source_type,
        )

    def _build_error_spans(
        self, text: str, contradicted: List[Dict[str, Any]]
    ) -> List[ErrorSpan]:
        """Locate contradicted claims in the original text and return ErrorSpans."""
        spans: List[ErrorSpan] = []
        for claim in contradicted:
            claim_text = claim.get("text", "")
            if not claim_text:
                continue
            start = text.find(claim_text)
            if start == -1:
                # Claim text may be paraphrased; try a substring match
                for i in range(len(text) - min(30, len(claim_text))):
                    fragment = claim_text[:30]
                    if text[i : i + len(fragment)].lower() == fragment.lower():
                        start = i
                        break
            if start >= 0:
                end = start + len(claim_text)
                correction = claim.get("correction", "")
                reason = "Contradicted claim"
                if correction:
                    reason += ": {}".format(correction[:200])
                spans.append(ErrorSpan(start=start, end=end, reason=reason))
        return spans

    def _build_corrected_text(
        self, text: str, contradicted: List[Dict[str, Any]]
    ) -> str:
        """Replace contradicted claims in the original text with their corrections."""
        corrected = text
        for claim in contradicted:
            claim_text = claim.get("text", "")
            correction = claim.get("correction", "")
            if claim_text and correction and claim_text in corrected:
                corrected = corrected.replace(claim_text, correction, 1)
        return corrected

    def __repr__(self) -> str:
        return (
            "VeroqFactCheck(min_confidence={}, block_on_contradiction={}, "
            "max_claims={})".format(
                self._min_confidence, self._block_on_contradiction, self._max_claims
            )
        )
