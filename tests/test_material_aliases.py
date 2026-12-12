"""沒有 WVASE .mat 檔時，舊的 .mat 名稱要能對應到 refractiveindex.info 的 CSV。"""
import numpy as np
import pytest

from ellipsometry.core.dispersion import MaterialLibrary


@pytest.fixture
def no_mat(monkeypatch):
    monkeypatch.setattr(MaterialLibrary, '_find_wvase_mat', classmethod(lambda cls, name: None))
    monkeypatch.setattr(MaterialLibrary, '_cache', {})


@pytest.mark.parametrize('name', sorted(MaterialLibrary.MAT_ALIASES))
def test_alias_resolves_without_mat(no_mat, name):
    real = {'mgo_g': 'MgO_g', 'silicon': 'Silicon', 'sio_palik_g': 'SiO_Palik_g'}.get(name, name)
    m = MaterialLibrary.get(real)
    wl = np.array([400.0, 633.0, 1000.0])
    n = m.n_complex(wl)
    assert np.all(np.isfinite(n))
    assert np.all(n.real > 1.0)


def test_alias_values_close(no_mat):
    wl = np.array([633.0])
    assert abs(MaterialLibrary.get('Silicon').n_complex(wl).real[0] - 3.88) < 0.05
    assert abs(MaterialLibrary.get('SiO2_thermal').n_complex(wl).real[0] - 1.457) < 0.01
    assert abs(MaterialLibrary.get('MgO_g').n_complex(wl).real[0] - 1.735) < 0.01


def test_unknown_still_raises(no_mat):
    with pytest.raises(FileNotFoundError):
        MaterialLibrary.get('NoSuchMaterial_xyz')
