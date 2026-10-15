# STCH-AMP

STCH-AMP is an iterative framework for antimicrobial peptide generation. It combines a Transformer-based generator with smooth Tchebycheff-guided latent optimization and feedback training to improve predicted antimicrobial activity and reduce hemolytic toxicity.

## How to Run

Prepare the `iter` and `mic_hc50` Conda environments and the required datasets and pretrained models. See [SETUP.md](SETUP.md) for environment setup instructions.

```bash
cd /data/zzt/amp_iterative_gen
source /data/zzt/app/miniconda3/etc/profile.d/conda.sh
conda activate iter
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Check inputs and preview the pipeline.
bash stch_amp/run.sh --seed 17 --dry-run

# Run the complete pipeline.
bash stch_amp/run.sh --seed 17
```

Each run automatically creates a new experiment under `outputs/experiment_NN/`. Configuration files are in `stch_amp/configs/`.
