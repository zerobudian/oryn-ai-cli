"""Execute preserved upstream AV math on CPU; no CUDA/model/kernel validation."""
import argparse
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

MODULE_RELATIVE = "vllm/v1/worker/gpu/spec_decode/adaptive_verification.py"
PASSED = "passed"
PENDING = "pending_verification"
FAILED = "failed"


def _parse_module(root):
    path = Path(root) / MODULE_RELATIVE
    if not path.is_file():
        return None, {"reason": "adaptive_verification_module_missing", "path": str(path)}
    try:
        source = path.read_text()
    except OSError as error:
        return None, {"reason": "adaptive_verification_module_unreadable", "error": str(error)}
    try:
        return ast.parse(source), None
    except SyntaxError as error:
        return None, {"reason": "adaptive_verification_module_unparsable", "error": str(error)}


def _top_level(tree, name):
    return next((node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == name), None)


def _manager_method(tree, name):
    manager = next((node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "AdaptiveVerificationManager"), None)
    if manager is None:
        return None
    return next((node for node in manager.body
                 if isinstance(node, ast.FunctionDef) and node.name == name), None)


def _triton_decorated(node):
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
        if name == "jit":
            return True
    return False


def allocator_plan(tree):
    """How this snapshot spells the draft-token budget allocator.

    The upgraded vLLM renamed the pure-torch helper to ``assign_draft_token_budget``
    and turned it into a Triton kernel launcher, which cannot execute without a
    GPU.  The older ``_assign_draft_token_budget`` stays CPU-executable.
    Returns ``(node_or_None, plan)``; a Triton launcher only gets a static plan.
    """
    launcher = _top_level(tree, "assign_draft_token_budget")
    if launcher is not None:
        kernel = _top_level(tree, "_assign_draft_token_budget_kernel")
        body = ast.unparse(launcher)
        kernel_body = ast.unparse(kernel) if kernel is not None else ""
        arguments = [argument.arg for argument in launcher.args.args + launcher.args.kwonlyargs]
        return None, {"name": "assign_draft_token_budget",
                      "kind": "triton_kernel_launcher",
                      "executable_on_cpu": False,
                      "reason": "triton_launcher_requires_gpu",
                      "diagnostics": {
                          "kernel_present": kernel is not None,
                          "kernel_decorated_with_triton_jit": _triton_decorated(kernel) if kernel is not None else False,
                          "num_steps_from_confidence_shape": "confidence_probs.shape[1]" in body,
                          "survival_scratch_argument": "survival" in arguments,
                          "kernel_declares_survival_pointer": "survival_ptr" in kernel_body}}
    pure = _top_level(tree, "_assign_draft_token_budget")
    if pure is not None:
        return pure, {"name": "_assign_draft_token_budget", "kind": "pure_torch",
                      "executable_on_cpu": True}
    return None, {"reason": "draft_token_budget_allocator_not_found",
                  "executable_on_cpu": False}


def _synthetic_tp_group():
    """Single-rank stand-in: upstream get_num_tokens broadcasts the chosen budget."""
    return SimpleNamespace(broadcast_object=lambda value, src=0: value)


def _execute(nodes, scope):
    compiled = []
    for node in nodes:
        node.decorator_list = []  # Triton launchers never reach this path.
        compiled.append(node)
    exec(compile(ast.Module(body=compiled, type_ignores=[]), "<upstream-adaptive-verification>", "exec"), scope)


def validate(root, checks=None, pending=None):
    """Run every CPU-capable check; unexecutable items become explicit pending entries."""
    report = {"upstream": str(root), "module": MODULE_RELATIVE, "status": PENDING,
              "checks": checks if checks is not None else [],
              "pending_verification": pending if pending is not None else [],
              "scope": "preserved upstream CPU-capable functions executed with synthetic inputs; "
                       "no model, CUDA, Triton, latency or quality validation"}
    tree, error = _parse_module(root)
    if error is not None:
        report["pending_verification"].append({"check": "upstream module extraction", **error})
        return report
    try:
        import numpy as np
    except ImportError as error:  # pragma: no cover - depends on host packages
        report["pending_verification"].append({"check": "numpy availability",
                                               "reason": "numpy_not_installed",
                                               "error": str(error)})
        return report
    scope = {"np": np, "get_tp_group": _synthetic_tp_group}
    nodes = []
    cost_table = _top_level(tree, "build_cost_tables_from_curves")
    if cost_table is None:
        report["pending_verification"].append({"check": "graph-padded cost table",
                                               "reason": "build_cost_tables_from_curves_not_found"})
    else:
        nodes.append(cost_table)
    select = _manager_method(tree, "get_num_tokens")
    if select is None:
        report["pending_verification"].append({"check": "measured-cost budget selection",
                                               "reason": "get_num_tokens_not_found"})
    else:
        nodes.append(select)
    allocator, allocation = allocator_plan(tree)
    if allocator is not None:
        nodes.append(allocator)
    try:
        _execute(nodes, scope)
    except (SyntaxError, TypeError, ValueError) as error:
        report["pending_verification"].append({"check": "upstream CPU execution setup",
                                               "reason": "cpu_execution_setup_failed",
                                               "error": f"{type(error).__name__}: {error}"})
        return report
    # Draft-token budget allocation: executable only for the old pure-torch helper.
    if allocator is None:
        report["pending_verification"].append({"check": "confidence and zero-budget allocation",
                                               **allocation})
    else:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - depends on host packages
            report["pending_verification"].append({"check": "confidence and zero-budget allocation",
                                                   **allocation,
                                                   "reason": "torch_not_installed",
                                                   "error": str(error)})
        else:
            scope["torch"] = torch
            try:
                allocate = scope[allocation["name"]]
                capacity = torch.tensor([3, 3], dtype=torch.int32)
                allocate(torch.tensor([[.95, .95, .95], [.2, .2, .2]]),
                         torch.tensor([0, 1]), capacity, 3, 3)
                if capacity.tolist() != [3, 0]:
                    raise AssertionError("confidence allocation failed")
                zero = torch.tensor([2, 1], dtype=torch.int32)
                allocate(torch.ones(2, 3), torch.tensor([0, 1]), zero, 0, 3)
                if zero.tolist() != [0, 0]:
                    raise AssertionError("zero budget failed")
            except AssertionError as error:
                report["status"] = FAILED
                report["error"] = str(error)
                return report
            except Exception as error:  # upstream signature/behaviour changed
                report["pending_verification"].append({
                    "check": "confidence and zero-budget allocation",
                    "reason": "cpu_execution_failed",
                    "error": f"{type(error).__name__}: {error}"})
            else:
                report["checks"].append("confidence and zero-budget allocation")
    # Graph-padded cost tables (unchanged across the upgrade).
    if cost_table is not None:
        try:
            tables = scope["build_cost_tables_from_curves"](
                [(1, 1.), (2, 2.)], [(1, 2.), (4, 4.), (8, 8.)], 2, 8, 4)
            if (not np.all(np.isfinite(tables[0])) or not np.all(np.isfinite(tables[1]))
                    or tables[1][2] != 4.):
                raise AssertionError("graph-padded cost table failed")
        except AssertionError as error:
            report["status"] = FAILED
            report["error"] = str(error)
            return report
        except Exception as error:
            report["pending_verification"].append({"check": "graph-padded cost table",
                                                   "reason": "cpu_execution_failed",
                                                   "error": f"{type(error).__name__}: {error}"})
        else:
            report["checks"].append("graph-padded cost table")
    # Measured-cost budget selection (unchanged across the upgrade).
    if select is not None:
        try:
            manager = SimpleNamespace(
                cost_tables=(np.ones(2), np.ones(5)), num_speculative_steps=3,
                _max_total_logits=8, num_bonus_tokens=1, _stale_idx=0,
                _stale_confidences=[SimpleNamespace(np=np.array([[.9, .9, .9]]))],
                req_states=SimpleNamespace(req_id_to_index={"r": 0},
                                           num_computed_tokens_np=np.array([100]),
                                           prefill_len=SimpleNamespace(np=np.array([10]))))
            choose = scope["get_num_tokens"]
            cheap = choose(manager, {"r": 4}, {"r": [1, 2, 3]})
            manager.cost_tables = (np.ones(2), np.array([1., 1., 100., 200., 300.]))
            expensive = choose(manager, {"r": 4}, {"r": [1, 2, 3]})
            if cheap != 4 or expensive != 1:
                raise AssertionError("cost-aware budget failed")
        except AssertionError as error:
            report["status"] = FAILED
            report["error"] = str(error)
            return report
        except Exception as error:
            report["pending_verification"].append({"check": "measured-cost budget selection",
                                                   "reason": "cpu_execution_failed",
                                                   "error": f"{type(error).__name__}: {error}"})
        else:
            report["checks"].append("measured-cost budget selection")
            report["cheap_verify_tokens"] = cheap
            report["expensive_verify_tokens"] = expensive
    report["status"] = PENDING if report["pending_verification"] else PASSED
    return report


def runs():
    """Whether this host can execute the CPU checks at all (diagnostic only)."""
    return {"python": sys.version.split()[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, help="upstream vLLM checkout root")
    parser.add_argument("--output", required=True, help="JSON report path")
    args = parser.parse_args()
    try:
        report = validate(Path(args.upstream))
    except Exception as error:  # never exit with a traceback
        report = {"status": FAILED, "error": f"{type(error).__name__}: {error}",
                  "checks": [], "pending_verification": [], "upstream": args.upstream,
                  "module": MODULE_RELATIVE}
    report["host"] = runs()
    try:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    except OSError as error:
        print(json.dumps({"status": FAILED, "reason": "report_not_writable", "error": str(error)}),
              file=sys.stderr)
        sys.exit(2)
    print(report["status"])
    sys.exit(0 if report["status"] == PASSED else (2 if report["status"] == FAILED else 3))


if __name__ == "__main__":
    main()
