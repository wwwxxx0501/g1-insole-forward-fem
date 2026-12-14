import pytest
from rigid_hall import audit


@pytest.mark.parametrize('family',['g1','fr3'])
def test_loaded_rigid_state(family):
    result=audit(family)
    assert len(result['cases'])==6
    for row in result['cases']:
        assert row['local_uT']<1e-6
        assert row['world_inverse_uT']<1e-6
        assert row['force_N']<1e-9
        assert row['moment_Nm']<1e-9
