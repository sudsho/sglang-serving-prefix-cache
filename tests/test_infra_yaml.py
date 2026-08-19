"""Infra sanity: the shipped YAML/JSON manifests parse.

The Helm/K8s/Grafana stack is infra we cannot bring up on a laptop (no GPU,
no cluster). What we CAN check offline is that every manifest is well formed:
plain YAML parses strictly, the Grafana dashboard is valid JSON, and each Helm
Go-template renders to a parseable YAML skeleton once its `{{ ... }}` actions
are stubbed out. Full validation still needs `helm lint` / `helm template`
(wired in ci/test.yml.example).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

PLAIN_YAML = [
    *sorted((ROOT / "k8s").glob("*.yaml")),
    *sorted((ROOT / "configs").glob("*.yaml")),
    ROOT / "monitoring" / "prometheus.yml",
    *sorted((ROOT / "monitoring" / "grafana-provisioning").glob("*.yaml")),
    ROOT / "docker-compose.yml",
    ROOT / "helm" / "sglang-serve" / "Chart.yaml",
    ROOT / "helm" / "sglang-serve" / "values.yaml",
]

HELM_TEMPLATES = sorted((ROOT / "helm" / "sglang-serve" / "templates").glob("*.yaml"))

_ACTION = re.compile(r"\{\{-?.*?-?\}\}")


def _stub_render(text: str) -> str:
    """Drop pure Go-template directive lines, replace inline actions with a
    scalar placeholder, so the remaining YAML skeleton is parseable."""
    out: list[str] = []
    for line in text.splitlines():
        if _ACTION.sub("", line).strip() == "":
            if line.strip() == "":
                out.append(line)  # keep genuine blank lines
            continue  # drop directive-only lines (if/range/end/include)
        out.append(_ACTION.sub("PLACEHOLDER", line))
    return "\n".join(out)


def test_plain_yaml_files_parse():
    for path in PLAIN_YAML:
        assert path.exists(), f"missing manifest: {path}"
        docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        assert docs, f"no documents parsed from {path}"


def test_grafana_dashboard_is_valid_json():
    dash = ROOT / "monitoring" / "grafana-dashboard.json"
    obj = json.loads(dash.read_text(encoding="utf-8"))
    assert "panels" in obj


def test_helm_templates_render_to_parseable_yaml():
    assert HELM_TEMPLATES, "no helm templates found"
    for path in HELM_TEMPLATES:
        rendered = _stub_render(path.read_text(encoding="utf-8"))
        docs = [d for d in yaml.safe_load_all(rendered) if d]
        assert docs, f"helm template did not render to YAML: {path}"
        assert any("kind" in d for d in docs), f"no kind in {path}"


def test_k8s_manifests_have_kind_and_apiversion():
    for path in sorted((ROOT / "k8s").glob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if doc is None:
                continue
            assert "apiVersion" in doc and "kind" in doc, f"{path} missing apiVersion/kind"
