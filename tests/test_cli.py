import hashlib
import json

import pytest
import yaml

from simplipy.__main__ import main

# Minimal operator set for the find-rules proposal-channel smoke test (kept tiny so the
# L<=3 mine completes in well under a second).
_SMOKE_OPERATORS = {
    "+": {"realization": "+", "alias": [], "inverse": "-", "arity": 2, "precedence": 1, "commutative": True},
    "*": {"realization": "*", "alias": [], "inverse": "/", "arity": 2, "precedence": 2, "commutative": True},
    "neg": {"realization": "simplipy.operators.neg", "alias": [], "inverse": "neg", "arity": 1, "precedence": 2.5, "commutative": False},
    "pow2": {"realization": "simplipy.operators.pow2", "alias": [], "inverse": "sqrt", "arity": 1, "precedence": 3, "commutative": False},
    "log": {"realization": "np.log", "alias": [], "inverse": "exp", "arity": 1, "precedence": 3, "commutative": False},
    "exp": {"realization": "np.exp", "alias": [], "inverse": "log", "arity": 1, "precedence": 3, "commutative": False},
}


class TestCLI:
    """Tests for the CLI entry point."""

    def test_help_exits_zero(self) -> None:
        """--help prints usage and exits with code 0."""
        with pytest.raises(SystemExit, match="0"):
            main(["--help"])

    def test_list_runs_without_error(self, capsys) -> None:
        """'list' subcommand runs without crashing."""
        main(["list"])
        captured = capsys.readouterr()
        # Should print at least one section header
        assert len(captured.out) > 0

    def test_find_rules_missing_engine_exits(self) -> None:
        """find-rules with a nonexistent engine exits with code 1."""
        with pytest.raises(SystemExit, match="1"):
            main(["find-rules", "-e", "nonexistent_engine_xyz",
                  "-c", "dummy.yaml", "-o", "out.json"])

    def test_resolve_rules_missing_engine_exits(self) -> None:
        """resolve-rules with a nonexistent engine exits with code 1."""
        with pytest.raises(SystemExit, match="1"):
            main(["resolve-rules", "-e", "nonexistent_engine_xyz",
                  "-o", "out.json"])

    def test_remove_unknown_asset_exits_cleanly(self, capsys) -> None:
        """remove of an unknown asset exits 1 with a clean message (not a traceback), and
        passes the NAME (regression: it previously passed the --type default 'engine')."""
        with pytest.raises(SystemExit, match="1"):
            main(["remove", "__nonexistent_asset_xyz__"])
        captured = capsys.readouterr()
        # the error names the asset the user asked for, not the removed --type flag's 'engine'
        assert "__nonexistent_asset_xyz__" in (captured.out + captured.err)

    def test_install_has_no_type_flag(self) -> None:
        """install takes only a name (+ --force); the vestigial --type flag is gone."""
        with pytest.raises(SystemExit):
            main(["install", "some_asset", "--type", "engine"])  # --type is no longer accepted

    def test_find_rules_forwards_proposals_config_key(self, tmp_path) -> None:
        """END-TO-END smoke of the proposal channel's reproduction path: one config +
        one command. A find-rules YAML with a `proposals:` key (consolidated artifact
        schema, extra keys ignored) certifies the proposal against the mined state; the
        certified rule lands in the output artifact and the provenance sidecar records
        the proposals file, its sha256, and the per-outcome counts."""
        (tmp_path / "rules.json").write_text("[]")
        engine_cfg = tmp_path / "engine.yaml"
        engine_cfg.write_text(yaml.safe_dump({"engine_generation": 2, "operators": _SMOKE_OPERATORS, "rules": "rules.json"}))
        proposals_file = tmp_path / "proposals.json"
        proposals_file.write_text(json.dumps({
            "schema": "llm-proposals-v1",
            "proposals": [{"source": ["*", "exp", "x0", "exp", "x0"],
                           "target": ["pow2", "exp", "x0"], "why": "e^x * e^x = (e^x)^2"}],
        }))
        mine_cfg = tmp_path / "find_rules.yaml"
        mine_cfg.write_text(yaml.safe_dump({
            "max_source_pattern_length": 3,
            "max_target_pattern_length": 3,
            "dummy_variables": 1,
            "extra_internal_terms": ["0", "1", "<constant>"],
            "n_samples": 256,
            "constants_fit_retries": 16,
            "seed": 7,
            "proposals": str(proposals_file),
            # MINT-level pin; the smoke vocabulary also carries hyper-operators,
            # whose Python realizations left simplipy.operators in 0.12, so the
            # promotion oracle (default-on) cannot realize them.
            "promote_sorts": False,
        }))
        out = tmp_path / "out" / "mined.json"
        main(["find-rules", "-e", str(engine_cfg), "-c", str(mine_cfg), "-o", str(out)])

        # exp(t)*exp(t) collects to pow(exp t, 2): the SAME state respelled, which the
        # serve ordering does not count as a reduction, and nothing expressible at this
        # target budget beats that state -- honest verdict 'rejected' (search
        # exhausted), never a coverage claim. No rule is minted for it.
        rules = {tuple(tuple(side) for side in rule) for rule in json.load(open(out))}
        assert not any(lhs[:1] == ("*",) and "exp" in lhs for lhs, _ in rules)
        sidecar = json.load(open(str(out) + ".provenance.json"))
        assert sidecar["proposals"]["file"] == str(proposals_file)
        assert sidecar["proposals"]["sha256"] == hashlib.sha256(proposals_file.read_bytes()).hexdigest()
        assert sidecar["proposals"]["count"] == 1
        assert sidecar["proposals"]["outcomes"] == {
            "certified": 0, "already_covered": 0, "rejected": 1, "duplicate": 0,
            "certified_then_dropped": 0}

    def test_find_rules_config_prune_and_relaxed_kruskal_honored(self, tmp_path) -> None:
        """The config is the single source of truth for the mine: `prune`,
        `relaxed_kruskal` and `confirm` keys must reach find_rules and be recorded in
        the provenance sidecar (a key the CLI silently dropped shipped an artifact
        that did not match its config's claims)."""
        (tmp_path / "rules.json").write_text("[]")
        engine_cfg = tmp_path / "engine.yaml"
        engine_cfg.write_text(yaml.safe_dump({"engine_generation": 2, "operators": _SMOKE_OPERATORS, "rules": "rules.json"}))
        mine_cfg = tmp_path / "find_rules.yaml"
        mine_cfg.write_text(yaml.safe_dump({
            "max_source_pattern_length": 3,
            "max_target_pattern_length": 3,
            "dummy_variables": 1,
            "extra_internal_terms": ["0", "1", "<constant>"],
            "n_samples": 256,
            "constants_fit_retries": 16,
            "seed": 7,
            "confirm": False,
            "relaxed_kruskal": False,
            "prune": "covered",
            # MINT-level pin; see test_find_rules_forwards_proposals_config_key.
            "promote_sorts": False,
        }))
        out = tmp_path / "mined.json"
        main(["find-rules", "-e", str(engine_cfg), "-c", str(mine_cfg), "-o", str(out)])
        params = json.load(open(str(out) + ".provenance.json"))["params"]
        assert params["prune"] == "covered"
        assert params["relaxed_kruskal"] is False
        assert params["confirm"] is False

    def test_find_rules_modes_mines_only_the_listed_files(self, tmp_path, capsys) -> None:
        """`--modes permissive` mines the permissive file alone, beside the f64 file already
        there, and leaves the f64 file as it is; the permissive file is the one the full mine
        wrote. An unknown mode name, and the retired `real`, are refused before any mining."""
        import os
        (tmp_path / "rules.json").write_text("[]")
        engine_cfg = tmp_path / "engine.yaml"
        engine_cfg.write_text(yaml.safe_dump({"engine_generation": 2, "operators": _SMOKE_OPERATORS, "rules": "rules.json"}))
        mine_cfg = tmp_path / "find_rules.yaml"
        mine_cfg.write_text(yaml.safe_dump({
            "max_source_pattern_length": 3, "max_target_pattern_length": 3,
            "dummy_variables": 1, "extra_internal_terms": ["0", "1"], "n_samples": 256,
            "constants_fit_retries": 4, "seed": 7, "promote_sorts": False}))
        out = tmp_path / "mined.json"
        files = [out, tmp_path / "mined_permissive.json"]
        main(["find-rules", "-e", str(engine_cfg), "-c", str(mine_cfg), "-o", str(out),
              "--reset-rules"])
        full = [f.read_bytes() for f in files]
        stamps = {files[0]: os.stat(files[0]).st_mtime_ns}
        files[1].unlink()
        (tmp_path / "mined_permissive.json.provenance.json").unlink()
        main(["find-rules", "-e", str(engine_cfg), "-c", str(mine_cfg), "-o", str(out),
              "--reset-rules", "--modes", "permissive"])
        assert [f.read_bytes() for f in files] == full
        assert {files[0]: os.stat(files[0]).st_mtime_ns} == stamps
        for name, message in (("f32", "unknown mode 'f32'"), ("real", "the real mode is retired")):
            with pytest.raises(SystemExit):
                main(["find-rules", "-e", str(engine_cfg), "-c", str(mine_cfg), "-o", str(out),
                      "--modes", name])
            assert message in capsys.readouterr().err

    def test_verify_mine_forwards_judge_fail_s(self, tmp_path, monkeypatch, capsys) -> None:
        """`verify-mine --judge-fail-s S` hands S to `verify_mine` as `judge_fail_s` (left out,
        the function's default, 600 s, stands), and a limit that is not a positive, finite
        number of seconds is refused before any check."""
        import simplipy.mining
        (tmp_path / "rules.json").write_text("[]")
        engine_cfg = tmp_path / "engine.yaml"
        engine_cfg.write_text(yaml.safe_dump({"engine_generation": 2, "operators": _SMOKE_OPERATORS, "rules": "rules.json"}))
        seen: list[dict] = []

        class _Checked(Exception):
            pass

        def record(rules_path, mode, operators, **kwargs):
            seen.append(kwargs)
            raise _Checked

        monkeypatch.setattr(simplipy.mining, 'verify_mine', record)
        command = ["verify-mine", str(tmp_path / "mined.json"), "--mode", "permissive", "-e", str(engine_cfg)]
        for extra, forwarded in (([], {'judge_processes': 4}),
                                 (["--judge-fail-s", "1800"], {'judge_processes': 4, 'judge_fail_s': 1800.0})):
            with pytest.raises(_Checked):
                main(command + extra)
            assert seen.pop() == forwarded
        for bad in ("0", "-5", "inf", "nan", "soon"):
            with pytest.raises(SystemExit):
                main(command + ["--judge-fail-s", bad])
            assert "number of seconds" in capsys.readouterr().err
        assert not seen

    def test_find_rules_unknown_config_key_rejected(self, tmp_path, capsys) -> None:
        """FAIL-CLOSED: an unknown find-rules config key is an error naming the key,
        never a silent no-op."""
        (tmp_path / "rules.json").write_text("[]")
        engine_cfg = tmp_path / "engine.yaml"
        engine_cfg.write_text(yaml.safe_dump({"engine_generation": 2, "operators": _SMOKE_OPERATORS, "rules": "rules.json"}))
        mine_cfg = tmp_path / "find_rules.yaml"
        mine_cfg.write_text(yaml.safe_dump({
            "max_source_pattern_length": 2,
            "max_target_pattern_length": 1,
            "n_samples": 256,
            "constants_fit_retries": 16,
            "confirm_rules": True,
        }))
        with pytest.raises(SystemExit, match="1"):
            main(["find-rules", "-e", str(engine_cfg), "-c", str(mine_cfg),
                  "-o", str(tmp_path / "mined.json")])
        assert "confirm_rules" in capsys.readouterr().err
