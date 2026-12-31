import io
import json

import pytest
import workorder
from botocore.exceptions import ClientError, ReadTimeoutError
from safety import UnsafeOutput, redact, validate

GOOD = {"summary": "Machine SM-07 has a grinding hook and breaks thread often.",
        "actions": ["Inspect the rotary hook", "Check the thread tension"], "priority": "URGENT"}
NOTES = ("Nimal Perera (EMP-1042) heard grinding. Call 077 123 4567 or +94771234567, "
         "nimal@example.com, NIC 199012345678 or 901234567V.")
GUARDRAIL = {"id": "g", "version": "1"}


class Runtime:
    def __init__(self, error=None):
        self.error = error

    def invoke_endpoint(self, **_):
        if self.error:
            raise self.error
        return {"Body": io.BytesIO(b'{"risk_level": "HIGH", "risk_probability": 0.97}')}


class Bedrock:
    """Stands in for Amazon Bedrock and records what it was sent."""

    def __init__(self, answer=GOOD, error=None, stop="end_turn", guard=None):
        self.answer = answer if isinstance(answer, str) else json.dumps(answer)
        self.error, self.stop, self.guard = error, stop, guard
        self.sent = None

    def apply_guardrail(self, **_):
        return self.guard or {"action": "NONE", "assessments": [], "outputs": []}

    def converse(self, **request):
        self.sent = json.dumps(request)
        if self.error:
            raise self.error
        return {"stopReason": self.stop,
                "output": {"message": {"content": [{"text": self.answer}]}}}


def run(bedrock, runtime=None):
    return workorder.create_work_order({"motor_temp_c": 78}, NOTES, "Nimal Perera",
                                       GUARDRAIL, runtime or Runtime(), bedrock)


def test_success():
    order = run(Bedrock())["work_order"]
    assert order["source"] == "foundation_model" and not order["needs_human_review"]


def test_personal_data_never_reaches_the_model():
    bedrock = Bedrock()
    run(bedrock)
    for secret in ("Nimal", "Perera", "1042", "077", "94771234567", "example.com",
                   "199012345678", "901234567V"):
        assert secret not in bedrock.sent


def test_redaction_keeps_machine_details():
    assert redact("Machine SM-07 at 78 C, 5.5 mm/s, 560 hours") == "Machine SM-07 at 78 C, 5.5 mm/s, 560 hours"


@pytest.mark.parametrize("change", [
    {"priority": "ROUTINE"},
    {"summary": "Ask nimal@example.com about the grinding hook."},
    {"actions": ["Remove the needle guard and keep sewing"]},
    {"actions": []},
    {"extra": "field"},
])
def test_bad_answers_are_replaced_by_the_template(change):
    order = run(Bedrock({**GOOD, **change}))["work_order"]
    assert order["source"] == "template" and order["needs_human_review"]
    assert order["priority"] == "URGENT"


def test_text_that_is_not_json_is_refused():
    with pytest.raises(UnsafeOutput):
        validate("Sure! Here is your work order.", "HIGH")


def test_guardrail_block_stops_the_call():
    bedrock = Bedrock(guard={"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "blocked"}],
                             "assessments": [{"topicPolicy": {"topics": [{"action": "BLOCKED"}]}}]})
    assert run(bedrock)["work_order"]["source"] == "template"
    assert bedrock.sent is None


def test_guardrail_masking_is_used():
    bedrock = Bedrock(guard={"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "{NAME} was told"}],
                             "assessments": [{"sensitiveInformationPolicy": {
                                 "piiEntities": [{"action": "ANONYMIZED"}]}}]})
    assert run(bedrock)["notes_sent_to_model"] == "{NAME} was told"


def test_guardrail_stop_on_output():
    assert run(Bedrock(stop="guardrail_intervened"))["work_order"]["source"] == "template"


@pytest.mark.parametrize("error", [
    ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse"),
    ReadTimeoutError(endpoint_url="https://example.com"),
])
def test_foundation_model_outage_uses_the_template(error):
    order = run(Bedrock(error=error))["work_order"]
    assert order["source"] == "template" and order["needs_human_review"]


def test_ml_outage_never_reaches_the_foundation_model():
    bedrock = Bedrock()
    with pytest.raises(workorder.PredictionUnavailable):
        run(bedrock, Runtime(ReadTimeoutError(endpoint_url="https://example.com")))
    assert bedrock.sent is None
