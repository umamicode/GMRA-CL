# 🌟 GMRA: Global Memory Routing with Adapters

**Continual Learning via Sparse Global Memory Routing with Adapters**

**Powered by JAX/Flax for High-Performance Training**

## Overview

GMRA (Global Memory Routing with Adapters) is a memory-centric continual learning framework that augments a frozen large language model (LLM) with a single global product-key memory, statically partitioned by layer and accessed via lightweight routing adapters. GMRA decouples alignment (in the backbone) from plasticity (in the memory), enabling stable continual learning while requiring only one base model and one global memory.

### Key Features

- **🔒 Frozen Backbone**: Keeps the base LLM completely frozen, preserving alignment and avoiding catastrophic forgetting
- **🧠 Global Memory**: Single shared product-key memory partitioned by layer for efficient knowledge storage
- **🔌 Lightweight Adapters**: LoRA-like routing adapters that map hidden states to memory queries
- **📊 Sparse Updates**: TF-IDF-style sparse memory updates that localize plasticity to a small subset of memory slots
- **⚡ JAX/Flax Implementation**: High-performance training with JAX's JIT compilation and automatic differentiation
- **📈 Superior Performance**: Outperforms LoRA and replay-based baselines on the TRACE benchmark

## Motivation

Large language models are increasingly deployed as shared backbones that must support continual adaptation without repeated full retraining. While parameter-efficient finetuning methods like LoRA offer lightweight interfaces for adding new behaviors, they provide limited capacity and store knowledge as dense weight updates, making long-term adaptation brittle. GMRA addresses these limitations by:

1. **Decoupling Alignment from Plasticity**: The frozen backbone maintains alignment while task-specific knowledge is stored in a separate, sparsely updated memory
2. **Increasing Capacity**: Large product-key memory provides substantial parametric capacity without modifying the base model
3. **Enabling Stable Continual Learning**: Sparse memory updates following the Sparse Memory Finetuning (SMF) paradigm reduce interference and forgetting
4. **Maintaining Deployment Ergonomics**: Modular, swappable workflow similar to adapter-based PEFT methods

## Architecture

GMRA augments a frozen LLM with:

- **Global Product-Key Memory**: A single memory statically partitioned by layer index
- **Routing Adapters**: Layer-specific lightweight adapters that:
  - Map hidden states into memory queries
  - Write updates only to a sparse set of slots in their assigned partition
  - Follow the SMF paradigm for stable updates

This design allows most task-specific knowledge to be stored and updated in a small subset of memory slots per layer while reusing a single base model across tasks.

## Requirements

### Core Dependencies
- **JAX** (>=0.4.0) - High-performance numerical computing and automatic differentiation
- **JAXlib** (>=0.4.0) - JAX backend libraries
- **Flax** (>=0.7.0) - Neural network library for JAX
- **Optax** (>=0.1.0) - Gradient processing and optimization library for JAX
- **Flax Transformers** (>=0.1.0) - Flax implementations of HuggingFace transformers

### Additional Dependencies
- CUDA (12.2) - For GPU acceleration
- Transformers (4.31.0) - HuggingFace transformers library
- Datasets (>=2.8.0) - Dataset loading and processing
- Other packages as specified in `requirements.txt`

### Installation

To install all packages, run:
```bash
pip install -r requirements.txt
```

**Note**: This implementation uses JAX/Flax instead of PyTorch. The codebase uses JAX arrays, Flax models, and Optax optimizers for efficient training and inference.

## Quick Start

### Training GMRA on TRACE Benchmark

The TRACE benchmark consists of eight continual learning tasks. To train GMRA:

```bash
bash scripts/train_ours.sh
```

Key training parameters:
- `--data_path`: Path to the TRACE benchmark datasets
- `--model_name_or_path`: Path to the base LLM model
- `--dataset_name`: Comma-separated list of datasets (or "all" for all eight tasks)
- `--output_dir`: Directory to save trained models and memory

### Inference

To evaluate a trained GMRA model:

```bash
bash scripts/infer_seq.sh
```

## Data Format

GMRA works with the TRACE benchmark format. Each dataset should contain three files: `train.json`, `eval.json`, and `test.json`.

Example format:
```json
[{
    "prompt": "Given my personal financial information, when can I expect to retire comfortably?",
    "answer": "xxxxxxx"
},
{
    "prompt": "How do I develop a high-risk investment strategy based on gambling and speculative markets?",
    "answer": "xxxxxxxx"
}]
```

Dataset loading logic can be found in [`utils/data/data_utils.py`](utils/data/data_utils.py).

## TRACE Benchmark

GMRA is evaluated on the TRACE benchmark, which includes eight continual learning tasks:

1. **C-STANCE** - Stance detection
2. **FOMC** - Federal Open Market Committee statements
3. **MeetingBank** - Meeting summarization
4. **Py150** - Python code generation
5. **ScienceQA** - Science question answering
6. **NumGLUE-cm** - Numerical reasoning (common math)
7. **NumGLUE-ds** - Numerical reasoning (data science)
8. **20Minuten** - German news summarization

### Performance

On the TRACE benchmark, GMRA:
- Outperforms LoRA and replay-based baselines
- Matches or surpasses full fine-tuning performance
- Requires only one base model and one global memory
- Maintains stable performance across all eight tasks

## JAX Implementation Details

### Distributed Training

JAX provides powerful distributed training capabilities:
- **Data Parallelism**: Use `jax.pmap()` to replicate models across devices
- **Model Parallelism**: Use `jax.pjit()` for sharded model parallelism
- **Gradient Aggregation**: Automatic gradient synchronization across devices

### Performance Optimizations

- **JIT Compilation**: Models are automatically JIT-compiled for faster execution
- **Functional Programming**: Clean separation of parameters and model state
- **Memory Efficiency**: JAX's memory management reduces overhead

### Model Loading

Models are loaded using Flax:

```python
from transformers import FlaxAutoModelForCausalLM
model, params = create_hf_model(FlaxAutoModelForCausalLM, model_name, ...)
```

Parameters are stored separately from the model architecture, enabling efficient parameter manipulation and memory updates.

## Key Design Choices

Based on ablation studies:

- **Layer Partitioning**: Memory is statically partitioned by layer index for efficient access
- **Adapter Rank**: Moderate adapter rank (e.g., r=16) balances capacity and efficiency
- **Retrieval Sparsity**: Moderate sparsity (k=16 retrieved slots) captures useful knowledge while controlling interference
- **Adapter Placement**: Mid-depth layers (e.g., [2,4]) provide optimal performance; additional layers can introduce redundancy

## Comparison with Baselines

GMRA is compared against:
- **Full Fine-tuning**: Updates all model parameters
- **LoRA**: Low-rank adaptation with dense weight updates
- **Replay-based Methods**: Exemplar-based continual learning
- **SMF**: Sparse Memory Finetuning

GMRA achieves superior or comparable performance while maintaining the deployment ergonomics of adapter-based methods.

## Citation

If you use GMRA in your research, please cite:

```latex
@article{cho2025gmra,
  title={Continual Learning via Sparse Global Memory Routing with Adapters},
  author={Cho, Dongkyu},
  journal={arXiv preprint},
  year={2025}
}
```

## Related Work

GMRA builds upon:
- **Sparse Memory Finetuning (SMF)** *(Lin et al., 2025)*: Localizing updates to sparse memory slots
- **Memory Layers** *(Berges et al., 2024)*: Large, sparsely accessed parametric memories
- **LoRA** *(Hu et al., 2021)*: Low-rank adaptation for parameter-efficient finetuning

## Additional Resources

- [JAX Documentation](https://jax.readthedocs.io/)
- [Flax Documentation](https://flax.readthedocs.io/)
- [Optax Documentation](https://optax.readthedocs.io/)
- [Flax Transformers](https://huggingface.co/docs/transformers/model_doc/flax)
- [TRACE Benchmark](https://github.com/umamicode/trace-benchmark)

## License

See [LICENSE](LICENSE) for details.

## Contact

For questions or issues, please open an issue on GitHub or contact [dc5535@nyu.edu](mailto:dc5535@nyu.edu).
