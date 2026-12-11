from pathlib import Path

import pytest

from koel_guidance.config import load_procedure, load_template

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "tests/fixtures/assemblies/surrogate_template.yaml"
PROCEDURE = ROOT / "tests/fixtures/procedures/surrogate_v1.yaml"


@pytest.fixture(scope="session")
def template():
    return load_template(TEMPLATE)


@pytest.fixture(scope="session")
def proc(template):
    return load_procedure(PROCEDURE, template)
