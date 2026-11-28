"""The confidence gate used by the legacy calibration harness (`make eval-calibrate`).

The notebook app no longer uses a gate (it never refuses); these tests keep
the eval-only gate and its calibration sweep honest.
"""

from __future__ import annotations

from app.retrieval.base import RetrievedChunk
from app.retrieval.confidence import ConfidenceGate


def chunk(vector_id: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=vector_id,
        text=f"chunk {vector_id}",
        page_number=1,
        chunk_index=vector_id,
        source_filename="paper.pdf",
        score=score,
    )


# --- the gate itself -------------------------------------------------------


def test_no_chunks_abstains() -> None:
    decision = ConfidenceGate(threshold=0.0).evaluate([])
    assert decision.abstained and decision.top_score is None


def test_everything_below_the_threshold_abstains() -> None:
    decision = ConfidenceGate(threshold=0.0).evaluate([chunk(0, -8.2), chunk(1, -9.9)])
    assert decision.abstained
    assert decision.top_score == -8.2
    assert "-8.20" in decision.reason


def test_a_chunk_exactly_on_the_threshold_passes() -> None:
    """>=, not >. An off-by-one here silently shifts every calibrated number."""
    decision = ConfidenceGate(threshold=2.5).evaluate([chunk(0, 2.5)])
    assert decision.passed


def test_chunks_below_the_threshold_are_dropped_from_what_reaches_the_model() -> None:
    """A chunk scored -9 is not evidence; passing it invites the model to cite noise."""
    decision = ConfidenceGate(threshold=0.0).evaluate([chunk(0, 6.1), chunk(1, -7.0)])
    assert decision.passed
    assert [c.vector_id for c in decision.chunks] == [0]


def test_the_top_score_does_not_depend_on_caller_ordering() -> None:
    decision = ConfidenceGate(threshold=0.0).evaluate([chunk(0, 1.0), chunk(1, 9.0)])
    assert decision.top_score == 9.0


def test_min_supporting_chunks_abstains_on_a_single_weak_hit() -> None:
    gate = ConfidenceGate(threshold=0.0, min_supporting_chunks=2)
    decision = gate.evaluate([chunk(0, 6.0), chunk(1, -1.0)])
    assert decision.abstained
    assert "need 2" in decision.reason


# --- score calibration flags ------------------------------------------


def test_the_real_retrievers_declare_their_score_calibration_honestly() -> None:
    """The guard is only as good as these flags; a wrong one re-opens the hole."""
    from app.retrieval.dense import DenseRetriever
    from app.retrieval.fusion import HybridRetriever
    from app.retrieval.reranker import RerankingRetriever
    from app.retrieval.sparse import SparseRetriever

    assert RerankingRetriever.emits_calibrated_scores is True
    assert DenseRetriever.emits_calibrated_scores is False
    assert SparseRetriever.emits_calibrated_scores is False
    assert HybridRetriever.emits_calibrated_scores is False


# --- calibration -----------------------------------------------------------


def test_the_sweep_uses_the_same_admits_call_the_service_uses() -> None:
    """A harness with its own copy of the gate logic calibrates the wrong gate."""
    from eval.harness.adversarial import AdversarialQuestion
    from eval.harness.calibrate import sweep

    adversarial = [
        AdversarialQuestion("a1", "q", "out_of_domain", "why", "gate"),
        AdversarialQuestion("a2", "q", "absent_detail", "why", "model"),
    ]
    rows = sweep(
        answerable_scores=[[5.0], [4.0]],
        adversarial_scores=[[-9.0], [6.0]],
        adversarial=adversarial,
        thresholds=[0.0],
    )
    row = rows[0]
    assert row.answerable_pass_rate == 1.0  # both answerable clear 0.0
    assert row.gate_catch_rate == 1.0  # the out_of_domain one is refused
    assert row.model_expected_caught_early == 0.0  # the absent_detail one passes
    assert row.youden_j == 1.0


def test_selection_will_not_trade_away_answerable_questions_for_catch_rate() -> None:
    """A gate that refuses real questions is a broken product, whatever it catches."""
    from eval.harness.calibrate import ThresholdRow, select

    greedy = ThresholdRow(8.0, 0.20, 1.00, 1.00, 1.00, 0.20)
    balanced = ThresholdRow(-2.0, 0.95, 0.93, 0.43, 0.15, 0.88)
    assert select([greedy, balanced], min_answerable_pass_rate=0.90) is balanced


def test_when_no_threshold_meets_the_floor_the_least_bad_one_is_reported() -> None:
    from eval.harness.calibrate import ThresholdRow, select

    a = ThresholdRow(4.0, 0.60, 1.0, 1.0, 1.0, 0.60)
    b = ThresholdRow(8.0, 0.20, 1.0, 1.0, 1.0, 0.20)
    assert select([a, b], min_answerable_pass_rate=0.95) is a
