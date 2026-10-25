"""Execute preserved upstream AV math on CPU; no CUDA/model/kernel validation."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace


def upstream_functions(root):
    """Execute exact preserved upstream CPU-capable functions, without CUDA imports."""
    import numpy as np
    import torch
    tree = ast.parse((root / "vllm/v1/worker/gpu/spec_decode/adaptive_verification.py").read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {
        "_assign_draft_token_budget", "build_cost_tables_from_curves"}]
    manager = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AdaptiveVerificationManager")
    nodes += [n for n in manager.body if isinstance(n, ast.FunctionDef) and n.name == "get_num_tokens"]
    for node in nodes:
        node.decorator_list = []
    scope = {"np": np, "torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(root), "exec"), scope)
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    scope = upstream_functions(Path(args.upstream))
    allocate = scope['_assign_draft_token_budget']
    capacity = torch.tensor([3, 3], dtype=torch.int32)
    allocate(torch.tensor([[.95, .95, .95], [.2, .2, .2]]), torch.tensor([0, 1]), capacity, 3, 3)
    if capacity.tolist() != [3, 0]:
        raise AssertionError('confidence allocation failed')
    zero = torch.tensor([2, 1], dtype=torch.int32)
    allocate(torch.ones(2, 3), torch.tensor([0, 1]), zero, 0, 3)
    if zero.tolist() != [0, 0]:
        raise AssertionError('zero budget failed')
    tables = scope['build_cost_tables_from_curves']([(1, 1.), (2, 2.)], [(1, 2.), (4, 4.), (8, 8.)], 2, 8, 4)
    if not np.all(np.isfinite(tables[0])) or not np.all(np.isfinite(tables[1])) or tables[1][2] != 4.:
        raise AssertionError('graph-padded cost table failed')
    manager = SimpleNamespace(cost_tables=(np.ones(2), np.ones(5)), num_speculative_steps=3,
        _max_total_logits=8, num_bonus_tokens=1, _stale_idx=0,
        _stale_confidences=[SimpleNamespace(np=np.array([[.9, .9, .9]]))],
        req_states=SimpleNamespace(req_id_to_index={'r': 0}, num_computed_tokens_np=np.array([100]),
                                  prefill_len=SimpleNamespace(np=np.array([10]))))
    select = scope['get_num_tokens']
    cheap = select(manager, {'r': 4}, {'r': [1, 2, 3]})
    manager.cost_tables = (np.ones(2), np.array([1., 1., 100., 200., 300.]))
    expensive = select(manager, {'r': 4}, {'r': [1, 2, 3]})
    if cheap != 4 or expensive != 1:
        raise AssertionError('cost-aware budget failed')
    Path(args.output).write_text(json.dumps({'status': 'passed', 'checks': [
        'confidence and zero-budget allocation', 'graph-padded cost table', 'measured-cost budget selection'],
        'cheap_verify_tokens': cheap, 'expensive_verify_tokens': expensive,
        'scope': 'exact upstream functions executed on CPU with synthetic inputs; no model, CUDA, latency or quality validation'}, indent=2)+'\n')


if __name__ == '__main__':
    main()
