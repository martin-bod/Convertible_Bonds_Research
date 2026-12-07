import cbresearch


def test_version_is_exposed() -> None:
    assert isinstance(cbresearch.__version__, str)
    assert cbresearch.__version__
