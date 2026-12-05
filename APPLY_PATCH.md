# Apply the JICFP research patch

This is an overlay ZIP, not a standalone repository. Extract into the root of the repository from `signal-proessing-watermarking--main(2).zip` (the directory containing `pyproject.toml` and `watermark_pipeline/`). Overwrite matching files. Keep existing data, configuration, and unchanged source. No deletions are required. The manifest lists SHA-256 for every patch file and expected base hashes for replaced files. Old validation files already present in the base remain historical.

Run from the merged repository root:

```bash
python -m pip install -e .
python -m unittest discover -s tests -p 'test_joint_feasibility.py'
python scripts/test_joint_feasibility_pilot.py
python scripts/reproduce_embedding_failures.py --data-dir benchmark_data_fast --output historical_embedding_regression.csv --all-original
bash scripts/run_all.sh --config configs/benchmark.json
```

Use a fresh result directory after changing code. The external regression needs the original DIV2K/COCO images; without them it must report failed/missing inputs. The full runner downloads/prepares data and runs the historical regression for seed 42. See `docs/joint_feasibility_revision.md` for the actual paired pilot and limitations.

The newest local pilot verified 12/12 natural-image embeddings at 50.2 dB for both variants, and 7/12 versus 6/12 at 54 dB. Four pathological inputs remained infeasible. The fallback is not a universal guarantee and can be slow. No native-paper reproduction, all-metric superiority or full benchmark completion is claimed.
