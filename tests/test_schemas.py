import pytest
from pydantic import ValidationError

from serving.schemas import BatchRequest, CustomerFeatures


def test_valid_payload_parses(valid_payload):
    c = CustomerFeatures(**valid_payload)
    assert c.customerID == "7590-VHVEG"
    assert c.tenure == 1


def test_optional_fields_may_be_missing():
    c = CustomerFeatures(customerID="A")
    assert c.tenure is None and c.Contract is None


@pytest.mark.parametrize("field,value", [
    ("tenure", -1),
    ("MonthlyCharges", -0.01),
    ("MonthlyCharges", 1e9),
    ("tenure", "abc"),
    ("tenure", True),
    ("SeniorCitizen", 2),
    ("gender", ""),
])
def test_invalid_values_rejected(valid_payload, field, value):
    valid_payload[field] = value
    with pytest.raises(ValidationError):
        CustomerFeatures(**valid_payload)


def test_extra_fields_forbidden(valid_payload):
    valid_payload["tenur"] = 3
    with pytest.raises(ValidationError):
        CustomerFeatures(**valid_payload)


def test_id_required(valid_payload):
    valid_payload.pop("customerID")
    with pytest.raises(ValidationError):
        CustomerFeatures(**valid_payload)


def test_unseen_category_is_accepted(valid_payload):
    valid_payload["PaymentMethod"] = "Crypto wallet"
    assert CustomerFeatures(**valid_payload).PaymentMethod == "Crypto wallet"


def test_batch_limits(valid_payload):
    with pytest.raises(ValidationError):
        BatchRequest(records=[])
    with pytest.raises(ValidationError):
        BatchRequest(records=[valid_payload] * 1001)
