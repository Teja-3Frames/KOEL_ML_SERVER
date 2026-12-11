"""A config that loads must mean exactly what it says."""
import copy

import pytest
import yaml

from conftest import PROCEDURE, TEMPLATE
from koel_guidance.config import ConfigError, load_procedure, parse_procedure, parse_template


def raw(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


@pytest.fixture
def tdoc():
    return raw(TEMPLATE)


@pytest.fixture
def pdoc():
    return raw(PROCEDURE)


def test_good_configs_load(template, proc):
    assert len(template.targets) == 10
    assert [s.id for s in proc.steps] == ["washers", "springs", "bolts"]
    assert proc.hard_ancestors["bolts"] == {"washers", "springs"}
    assert proc.dependents["washers"] == {"springs", "bolts"}
    assert proc.expected_component("S3") == "spring"


def test_template_found_automatically():
    assert load_procedure(PROCEDURE).template_id == "surrogate_plate_v1"


# ------------------------------------------------------------------ template errors

@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(colour="red"), "unknown key"),
    (lambda d: d["targets"].append({"id": "L1", "xy": [1, 1], "radius_mm": 5}), "duplicate target"),
    (lambda d: d["targets"][0].update(radius_mm=0), "positive"),
    (lambda d: d["targets"][0].update(radus_mm=5), "unknown key"),
    (lambda d: d["targets"][0].update(xy=[999, 10]), "outside the plate"),
    (lambda d: d.update(landmarks=d["landmarks"][:3]), "exactly"),
    (lambda d: d["landmarks"].reverse(), "in that order"),
    (lambda d: d.update(max_rotation_deg=60), "between 0 and 45"),
    (lambda d: d.update(placement="upright"), "fixed_orientation or any_orientation"),
    (lambda d: (d.update(placement="any_orientation"), d.pop("max_rotation_deg")), "asymmetric"),
    (lambda d: d.update(schema_version="v0"), "schema_version"),
])
def test_template_rejects(tdoc, mutate, message):
    mutate(tdoc)
    with pytest.raises(ConfigError, match=message):
        parse_template(tdoc)


# ------------------------------------------------------------------ procedure errors

@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(extra=1), "unknown key"),
    (lambda d: d["steps"][0].update(critcal=True), "unknown key"),            # typo must not pass
    (lambda d: d["policy"].update(verify_timout_s=3), "unknown key"),
    (lambda d: d["steps"].append(copy.deepcopy(d["steps"][0])), "duplicate step"),
    (lambda d: d["steps"][0].update(targets=["L1", "L9"]), "not in template"),
    (lambda d: d["steps"][1].update(targets=["L1", "S2"]), "used by both"),
    (lambda d: d["steps"][0].update(requires=["bolts"]), "cycle"),
    (lambda d: d["steps"][1].update(requires=["glue"]), "unknown step"),
    (lambda d: d["steps"][0].update(component="nut"), "not in components"),
    (lambda d: d["steps"][0].update(critical="yes"), "true or false"),
    (lambda d: d["steps"][0].update(targets=[]), "non-empty"),
    (lambda d: d["policy"].update(on_wrong_component="stop"), "halt or warn"),
    (lambda d: d["policy"].update(verify_timeout_s=-1), "positive"),
    (lambda d: d.update(template="other_plate"), "does not match"),
    (lambda d: d.update(steps=[]), "at least one step"),
])
def test_procedure_rejects(template, pdoc, mutate, message):
    mutate(pdoc)
    with pytest.raises(ConfigError, match=message):
        parse_procedure(pdoc, template)


# ------------------------------------------------------------------ the real board configs

def test_msl_board_configs():
    from conftest import ROOT
    from koel_guidance.config import load_procedure
    proc = load_procedure(ROOT / "configs/procedures/msl_board_v1.yaml")
    assert [s.id for s in proc.steps] == ["bolts", "washers", "small_bolts", "tnuts", "pulleys"]
    assert len(proc.step_of_target) == 20
    assert proc.expected_component("C4P3") == "tnut"
    assert proc.hard_ancestors["pulleys"] == {"bolts", "washers", "small_bolts", "tnuts"}
