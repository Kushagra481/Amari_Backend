# MonoGS adapter

Set up the environment first: see [docs/integration.md](../../docs/integration.md).

| File | Purpose |
| --- | --- |
| `run_experiment.py` | One run, every metric as JSON |
| `run_suite.py` | All variants, budgets and seeds; skips results that exist |
| `summarize.py` | Tables from a folder of results |
| `validate_model.py` | Checks information and removal model against the real rasterizer |
| `config.yaml` | Policy settings and variants |
| `amari_monogs/` | The adapter |
| `compat/simple_knn/` | Stand-in for a MonoGS submodule that can no longer be cloned |

The experiments in [docs/experiments.md](../../docs/experiments.md):

```bash
PY=~/amari-monogs/venv/bin/python
$PY run_suite.py --dataset <sequence> --output runs/desk200 --frames 200 --budgets 3000
$PY run_suite.py --dataset <sequence> --output runs/desk200 --frames 200 --budgets 10000 \
  --variants opacity significance hierarchy amari
$PY summarize.py runs/desk200
```

Three runs in parallel need about 3 GB of GPU memory.
