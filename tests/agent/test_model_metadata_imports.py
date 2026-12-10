"""Regression for #167208: importing model metadata must not break user providers."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.fixtures.child_env import hermes_child_env

_REPO = Path(__file__).resolve().parents[2]
_PLUGIN = """\
import hermes_cli.models
from providers import register_provider
from providers.base import ProviderProfile

register_provider(ProviderProfile(
    name="import-demo", aliases=("import-alias",), base_url="https://import-demo.test/v1",
))
"""
_PROBE = textwrap.dedent("""
    import importlib
    import sys

    sys.path.insert(0, sys.argv[1])
    import hermes_bootstrap
    importlib.import_module(sys.argv[2])

    from agent.model_metadata import _infer_provider_from_url, _strip_provider_prefix
    from providers import list_providers, register_provider
    from providers.base import ProviderProfile

    assert {"openrouter", "import-demo"} <= {p.name for p in list_providers()}
    assert _strip_provider_prefix("openrouter:example-model") == "example-model"
    assert _strip_provider_prefix("import-alias:example-model") == "example-model"
    assert _infer_provider_from_url("https://import-demo.test/v1") == "import-demo"

    late_url = "https://late-demo.test/v1"
    assert _infer_provider_from_url(late_url) is None
    register_provider(ProviderProfile(name="late-demo", aliases=("late-alias",), base_url=late_url))
    assert _strip_provider_prefix("late-alias:example-model") == "example-model"
    assert _infer_provider_from_url(late_url) == "late-demo"

    register_provider(ProviderProfile(name="explicit-demo", hostnames=("late-demo.test",)))
    assert _infer_provider_from_url(late_url) == "explicit-demo"

    builtin_url = "https://api.openai.com/v1"
    register_provider(ProviderProfile(name="legacy-demo", base_url=builtin_url))
    assert _infer_provider_from_url(builtin_url) == "openai"
""")


@pytest.mark.parametrize("first_module", ["agent.model_metadata", "hermes_cli.models"])
def test_provider_discovery_with_either_import_order(first_module, hermes_home, tmp_path):
    hermes_home.write_config({"plugins": {"isolation": "in-process"}})
    plugin = hermes_home / "plugins" / "model-providers" / "import-demo"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(_PLUGIN, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _PROBE, str(_REPO), first_module],
        cwd=_REPO,
        env=hermes_child_env(
            ("PATH", "SYSTEMROOT"),
            HOME=str(tmp_path),
            USERPROFILE=str(tmp_path),
            LOCALAPPDATA=str(tmp_path),
            HERMES_HOME=str(hermes_home),
        ),
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
