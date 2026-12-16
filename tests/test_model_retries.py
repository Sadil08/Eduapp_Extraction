import os


def test_a_model_call_is_tried_once_unless_told_otherwise():
    """AIG-7: the backend owns retrying; retrying here too multiplied the bill."""
    import config
    if "MODEL_MAX_RETRIES" not in os.environ:
        assert config.MODEL_MAX_RETRIES == 1
