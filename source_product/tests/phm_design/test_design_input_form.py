"""Offline editor serialization, conditional fields and strict bundle compatibility."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest

from examples.design_input.make_bundles import make_bundles
from phm_design.design_input.catalog import build_schema, validate_contract
from scripts.render_design_input_form import TEMPLATES, main, render


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    folder = tmp_path_factory.mktemp("offline-form") / "examples"
    make_bundles(folder)
    return folder


def _contracts(examples):
    return {k: json.loads((examples / k / "contract.json").read_text(encoding="utf-8"))
            for k in TEMPLATES}


def _payload(page):
    return re.search(r'<script type="application/json" id="seed">(.*?)</script>', page).group(1)


def test_standalone_generator_with_no_training_packages(examples, tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/render_design_input_form.py"
    out = tmp_path / "new" / "form.html"
    subprocess.run([sys.executable, "-I", "-S", str(script), "--examples", str(examples),
                    "--output", str(out)], cwd=tmp_path, check=True)
    page = out.read_text(encoding="utf-8")
    payload = json.loads(_payload(page))
    assert payload["schema"] == build_schema()
    assert payload["templates"] == _contracts(examples)
    assert len(payload["templates"]) == 6
    assert "python -m phm_design.design_input check --bundle my-data --output check.json" in page
    assert "connect-src 'none'" in page
    assert not re.search(r"<(?:script|link|iframe|img)\b[^>]*(?:src|href)=", page, re.I)


def test_template_text_cannot_create_markup(examples):
    contracts = _contracts(examples)
    payload = '</script><img src=x onerror="alert(1)"><script>&\u2028'
    contracts["pump"]["asset"]["description"] = payload
    page = render(contracts)
    assert page.count("</script>") == 2
    assert "<img" not in page
    assert ".innerHTML" not in page
    assert json.loads(_payload(page))["templates"]["pump"]["asset"]["description"] == payload


def test_invalid_template_stops_generation(examples, tmp_path):
    for name, body in _contracts(examples).items():
        if name == "sorting":
            body["task"]["unsupported"] = True
        (tmp_path / name).mkdir()
        (tmp_path / name / "contract.json").write_text(json.dumps(body), encoding="utf-8")
    out = tmp_path / "bad.html"
    with pytest.raises(SystemExit):
        main(["--examples", str(tmp_path), "--output", str(out)])
    assert not out.exists()


def test_javascript_editor_and_export_against_actual_example_headers(examples, tmp_path):
    # Node is optional. Use its standard Web APIs to exercise the same offline code
    # as the browser without requiring a web server, npm packages or a display.
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 18:
        pytest.skip("optional JavaScript checks require Node 18+")
    contracts = _contracts(examples)
    page = render(contracts)
    logic = page.split("<script>\n", 1)[1].split("const select = $('example');", 1)[0]
    driver = "const document={getElementById:()=>({textContent:" + json.dumps(_payload(page)) + "})};\n"
    checks = r"""
const assert = require('node:assert/strict'), fs = require('node:fs');
(async () => {
  assert.throws(() => parse('{"name":0,"na\\u006de":1}'), /重复/);
  const unknown = {...templates.pump,extra:true};
  assert.throws(() => parse(JSON.stringify(unknown)), /未知/);
  for (const [key,c] of Object.entries(templates)) {
    if (key==='pump-update') {
      assert.equal(issues(c)[0][0],'/lifecycle/parent_version');
      c.lifecycle.parent_version='a'.repeat(64);
    }
    assert.deepEqual(issues(c),[]);
    assert.deepEqual(parse(JSON.stringify(c)),c);
    const archive = zip(buildFiles(c));
    fs.writeFileSync(key+'.zip',Buffer.from(await archive.arrayBuffer()));
  }
  contract = copy(templates.pump);
  setMonitor(contract,false);
  delete contract.acceptance;
  delete contract.task.healthy_label;
  assert.deepEqual(issues(contract),[]);
  assert.equal(shape(contract).canRegister,false);
  assert(!('statistic' in contract.input.channels[0]));
  assert(!('scale_floor' in contract.input.channels[0]));
  assert(!('calibration.csv' in buildFiles(contract)));
  fs.writeFileSync('binary.json',JSON.stringify(contract));
  setMonitor(contract,true);
  assert(issues(contract).some(([path]) => path==='/task/healthy_label'));
  assert(issues(contract).some(([path]) => path==='/input/channels/0/scale_floor'));
  contract.task.kind='forecasting';
  revise('/task/kind');
  assert(issues(contract).some(([path]) => path==='/task/horizon_seconds'));
  assert(!('labels' in contract.task));
  assert(!('search' in contract));
  assert(!('monitor' in contract));
  assert.equal(contract.objective.metric,'mae');
  contract.input.channels[0].name='TARGET';
  assert(issues(contract).some(([path]) => path==='/input/channels/0/name'));
  assert(issues(blank()).some(([path]) => path==='/project_id'));
})().catch(err => {console.error(err);process.exitCode=1;});
"""
    subprocess.run([node, "--input-type=commonjs"], input=driver + logic + checks,
                   text=True, encoding="utf-8", cwd=tmp_path, check=True)
    binary = json.loads((tmp_path / "binary.json").read_text(encoding="utf-8"))
    assert validate_contract(binary) == []
    for name, expected in contracts.items():
        with ZipFile(tmp_path / f"{name}.zip") as archive:
            assert archive.testzip() is None
            if name == "pump-update":
                expected["lifecycle"]["parent_version"] = "a" * 64
            assert json.loads(archive.read("my-data/contract.json")) == expected
            paths = {p.name: p for p in (examples / name).glob("*.csv")}
            if expected["input"]["layout"] == "sequence":
                paths["signals/example.csv"] = next((examples / name / "signals").glob("*.csv"))
            assert set(archive.namelist()) == {"my-data/" + f for f in [*paths, "contract.json"]}
            for key, path in paths.items():
                header = path.read_text(encoding="utf-8").splitlines()[0]
                assert archive.read("my-data/" + key).decode("utf-8").splitlines() == [header]
