import json
from typing import Literal, assert_type, get_args

import pytest
from pydantic import ValidationError

from transcribe.model import Failure
from transcribe.wire import Error, message

FailureCode = Literal[1, 2, 75, 77]


def test_failure_defaults_to_processing_error():
    default = Failure("probe").code
    assert_type(default, FailureCode)
    assert type(default) is int and default == 1


@pytest.mark.parametrize("code", get_args(FailureCode))
def test_wire_error_preserves_exit_code(code: FailureCode):
    error = message.validate_json(json.dumps({"message": "probe", "code": code}))
    assert isinstance(error, Error)
    assert_type(error.code, FailureCode)
    assert type(error.code) is int and error.code == code


@pytest.mark.parametrize("code", [0, 3, 76, True, 1.0, "1", None])
def test_wire_error_rejects_invalid_exit_code(code: object):
    with pytest.raises(ValidationError):
        message.validate_json(json.dumps({"message": "probe", "code": code}))
