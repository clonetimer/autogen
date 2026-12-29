"""Composable neural designs. JSON contracts can be used without torch installed."""
from .documents import convert_v6, read_cards, samples, transfer_cards, write_cards
from .protocol import default_components, schemas, validate_cards, validate_document
from .search import NoCandidate, plan
from .study import design, evaluate, preflight


def predict(cards, artifact, windows):
    """Predict from a verified numerical artifact and a batch in declared channel order."""
    from .learning import predict as run
    return run(cards, artifact, windows)


__all__ = ["convert_v6", "read_cards", "write_cards", "samples", "transfer_cards",
           "default_components", "schemas", "validate_cards", "validate_document",
           "NoCandidate", "plan", "preflight", "design", "evaluate", "predict"]
