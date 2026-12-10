
# ReLoMAML: Reusing Low-Rank Adaptation Capacity for Parameter-Efficient Meta-Learning

Official implementation of **ReLoMAML**, a parameter-efficient extension of Model-Agnostic Meta-Learning (MAML) for few-shot image classification.

## Authors

- Mobina Ziaseraji 
- Mohammad Reza Eslahchi 
- Saeed Reza Kheradpisheh

## Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

The implementation supports:

- miniImageNet
- tieredImageNet

Prepare the datasets in the format expected by the Torchmeta loaders and specify the data directory using `--folder`.

## Training

Example: training on miniImageNet in the 5-way 1-shot setting:

```bash
python main.py \
  --dataset miniImageNet \
  --folder ./data \
  --use-cuda \
  --N_ways 5 \
  --K_shots_for_support 1 \
  --K_shots_for_query 15 \
  --enable_rotation
```

For 5-shot classification, set `--K_shots_for_support 5`.

To use tieredImageNet, set `--dataset tieredImageNet`.

## Evaluation

To evaluate a trained model:

```bash
python main.py --test --use-cuda \
  --folder ./data \
  --dataset_for_source miniImageNet \
  --dataset_for_target miniImageNet \
  --N_ways 5 \
  --K_shots_for_support 1 \
  --K_shots_for_query 15 \
  --test_num_update_step 10 \
  --flags best \
  --load_path /path/to/best_checkpoint.th
```

For the full list of available arguments:

```bash
python main.py --help
```

## Acknowledgment

The implementation builds on [Torchmeta](https://github.com/tristandeleu/pytorch-meta).
