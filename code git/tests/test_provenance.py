"""Verify the organized scientific functions against recorded source ASTs."""
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def ast_sha(node):
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def test_original_engine_numerical_functions_are_preserved():
    record = json.loads((ROOT / "docs/core_engine_provenance.json").read_text(encoding="utf8"))
    source = (ROOT / record["destination"]).read_text(encoding="utf8")
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for item in record["preserved_functions"]:
        matches = [node for node in functions if node.name == item["name"] and ast_sha(node) == item["ast_sha256"]]
        assert matches, item["name"]
    assert len(record["preserved_functions"]) >= 100


def test_final_v6_numerical_loop_is_preserved():
    record = json.loads((ROOT / "docs/nested_runner_provenance.json").read_text(encoding="utf8"))
    tree = ast.parse((ROOT / record["destination"]).read_text(encoding="utf8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for item in record["preserved_functions"]:
        assert ast_sha(functions[item["name"]]) == item["ast_sha256"]
    body = next(node for node in functions["_v6_run"].body if isinstance(node, ast.Try)).body[0]
    assert ast_sha(body) == record["numerical_loop_ast_sha256"]
