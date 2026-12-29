"""Field evidence, information requirements and component capabilities."""
from .annotations import annotation_schema, blank_annotations, check_annotations
from .capability import CAPABILITIES, capabilities, capability_schema, trace
from .continuous import split_csv
from .intake import headers, load_batch, load_unlabeled, unlabeled_headers
from .protocol import assess, assess_unlabeled, schemas as _schemas, validate_document
from .waves import explore, pretrain, read_wave_case
from .workflow import evaluate_case, fit_case, read_case, review


def schemas():
    return {**_schemas(), "capabilities": capability_schema(), "annotations": annotation_schema()}


__all__ = [
    "CAPABILITIES", "capabilities", "trace", "schemas", "validate_document", "assess",
    "assess_unlabeled", "headers", "unlabeled_headers", "load_batch", "load_unlabeled",
    "split_csv", "read_wave_case", "explore", "blank_annotations", "check_annotations",
    "pretrain", "read_case", "review", "fit_case", "evaluate_case",
]
