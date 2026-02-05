# Fusion Graph Structure Learning-Based Multivariate Time Series Anomaly Detection With Structured Prior Knowledge

This is a PyTorch implementation of the paper "[Fusion Graph Structure Learning-Based Multivariate Time Series Anomaly Detection With Structured Prior Knowledge]((https://ieeexplore.ieee.org/document/10679558))".

## Installation

Install the dependency using the following command:

```bash
pip install -r requirements.txt
```

* torch
* scipy>=0.19.0
* numpy>=1.12.1
* pandas>=0.19.2
* pyyaml
* statsmodels
* tensorflow>=1.3.0
* tables
* future

## Train Model

When you train the model, you can run:

```bash
# Use METR-LA dataset
python train.py --config_filename=data/model/para_la.yaml --temperature=0.5

## Design your own model

You can directly modify the model in the "model/pytorch/model.py" file.

## Citation

If you use this repository, e.g., the code and the datasets, in your research, please cite the following paper:
```
@article{2024Fusion,
  title={Fusion Graph Structure Learning-Based Multivariate Time Series Anomaly Detection With Structured Prior Knowledge},
  author={ He, Shiming  and  Li, Genxin  and  Xie, Kun  and  Sharma, Pradip Kumar },
  journal={IEEE Transactions on Information Forensics and Security},
  volume={19},
  pages={8760-8772},
  year={2024},
}
```

