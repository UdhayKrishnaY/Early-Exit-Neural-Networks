# Early Exit Neural Networks

Code and experiments comparing Dynamic Early-Exit models against static baselines across vision, text, and tabular datasets, plus GPU latency benchmarks on an NVIDIA RTX 4060.

## Datasets & Models
- CIFAR-10: CNN with intermediate exit heads
- AG News: BiLSTM with confidence-based early exits
- Dry Bean: MLP with intermediate classifiers
- MNIST: Initial baseline experiments

## Files
- `main_static_*.py`: Static baseline training and evaluation
- `main_dynamic_*.py`: Dynamic early-exit training and inference
- `final_analysis_*.py`: Exit distribution, average execution depth, and RTX 4060 latency benchmarks
- `utils/`: Model architectures and helper functions
- `plots/` & `reports/`: Saved figures and metric logs

## Summary of Results
| Dataset | Avg. Layers Executed | Accuracy Change |
| :--- | :---: | :---: |
| CIFAR-10 | -18.62% | -2.02% |
| AG News | -55.78% | +0.53% |
| Dry Bean | -51.77% | -0.15% |

## Run
```bash
pip install -r requirements.txt
python main_dynamic_cifar.py
