import pytest


@pytest.fixture
def instance_data_class(load_source_module):
    return load_source_module('structures').InstanceData_


def test_accepts_sized_fields_without_mmengine_length_assertion(
        instance_data_class):
    data = instance_data_class()

    data.points = [1, 2]
    data.labels = [3]

    assert data.points == [1, 2]
    assert data.labels == [3]


def test_rejects_non_sized_fields(instance_data_class):
    data = instance_data_class()

    with pytest.raises(AssertionError, match='must contain'):
        data.score = 1


def test_private_field_names_remain_immutable(instance_data_class):
    data = instance_data_class()

    with pytest.raises(AttributeError, match='immutable'):
        data._data_fields = set()
