import importlib.util
from pathlib import Path


def _load_verifier():
    path = Path(__file__).parents[1] / "seawulf" / "verify_against_t4.py"
    spec = importlib.util.spec_from_file_location("verify_against_t4", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_allocation_offenders_reads_nested_component_coverage():
    verifier = _load_verifier()
    coverage = {
        "components": {
            "vision": {"mismatched_modules": ["model.vision.a"]},
            "connector": {"mismatched_modules": []},
            "language": {"mismatched_modules": ["model.text.b"]},
        },
        "unclassified_quantized_modules": ["other.c"],
    }
    mismatched, unclassified = verifier.allocation_offenders(coverage)
    assert mismatched == ["model.vision.a", "model.text.b"]
    assert unclassified == ["other.c"]


def test_allocation_offenders_accepts_clean_coverage():
    verifier = _load_verifier()
    coverage = {
        "components": {
            "vision": {"mismatched_modules": []},
            "connector": {"mismatched_modules": []},
            "language": {"mismatched_modules": []},
        },
        "unclassified_quantized_modules": [],
    }
    assert verifier.allocation_offenders(coverage) == ([], [])
