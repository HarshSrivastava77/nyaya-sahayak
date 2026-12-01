import nyaya
from nyaya.config import Settings


def test_package_and_settings_load() -> None:
    assert nyaya.__version__ == "0.1.0"
    assert Settings(_env_file=None).app_name == "NyayaSahayak"
