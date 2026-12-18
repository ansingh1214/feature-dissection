# feature-dissection

Code and annotations for
[Executable annotations of SAE features](https://arxiv.org/abs/2612.29416)
(ICLR 2027).

Each SAE feature is annotated as a monotone linear threshold function
over (offset, token) literals, and evaluated as a per-token detector on
held-out text. Annotations for every feature of three GemmaScope
dictionaries and of InterPLM (ESM2-650M) are on
[Hugging Face](https://huggingface.co/datasets/ansingh1214/feature-dissection).

```python
from feature_dissection.annotations import Annotations

a = Annotations.open("annotations/text_gemmascope_l19_w65k_l0_63_t015")
print(a.show(27607))
# f27607  F1 0.983  ▁as@0 0.98, ▁such@-1 0.52, such@-1 0.11, ▁such@-2 0.04
```

To read an annotation, consider its tokens (`▁` denotes a leading space),
offsets (the number after `@`) and weights, and think of them as a
puzzle: the objective is to combine literals, each an (offset, token)
pair, so that their weights sum to ≥ 1.

For example, consider three sentences: "It was about twice as large.",
"We need such good tools as these." and "We sell tools such as hammers."
For each, we want to know whether the feature fires on `as`. Without
`▁as@0` the other weights cannot reach 1, so `as` is the only token
where it can fire. We center each sentence on `as` and look at the
weights, their sum, and where the feature is active (highlighted in
red), as shown below:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/annotation-dark.svg">
  <img src="docs/annotation-light.svg" width="504" alt="Three sentences scored at the token as. In &quot;was about twice as&quot; and &quot;such good tools as&quot; the weights sum to 0.98, below the threshold 1. In &quot;sell tools such as&quot; they sum to 1.50 and the feature fires on as.">
</picture>

In the first example, the single token `as` is not sufficient to cross
the threshold. In the second, the sentence has the correct tokens, but
`such` appears three positions before `as`, an offset with no weight. In
both cases the feature does not fire on `as`. In the final example,
`such` is at the correct offset, the sum crosses the threshold, and the
feature fires on `as`.

The F1 (0.983 here) measures how well the annotation predicts whether
the feature fires on held-out text.

## Annotations

The annotations from the paper are on
[Hugging Face](https://huggingface.co/datasets/ansingh1214/feature-dissection),
where each folder corresponds to a single dictionary. The example above
uses the layer-19 65k dictionary of GemmaScope, which can be downloaded
by running:

```
pip install huggingface_hub git+https://github.com/ansingh1214/feature-dissection
hf download ansingh1214/feature-dissection --repo-type dataset \
    --include "text_gemmascope_l19_w65k_l0_63_t015/*" --local-dir annotations
```

## Pipeline

While the code here reproduces the runs in the paper, it can be used to
annotate any dictionary with any alphabet (token types) with minimal
edits. Only the step where the feature activations are computed is
specific to the model and the dictionary. The pipeline is shown below:

```
corpus ──────────────> token shards ──┐
                                      ├──> activations ──> index ──> annotations ──> run folder
model + dictionary ───────────────────┘
```

As an example, consider annotating the first 4,096 features of the
layer-19 65k dictionary of GemmaScope on 2M tokens (≈ 13 minutes on a
GH200 GPU). The first step is to clone the repository and install it:

```
git clone https://github.com/ansingh1214/feature-dissection
cd feature-dissection
pip install -e ".[encode,gpu]"
```

The second step is to fix the corpus (the text on which the features
are annotated). `make_shards.py` streams 2M tokens from the Pile, and
writes the token shards along with the alphabet, which here is the
vocabulary of the tokenizer:

```
python scripts/text/make_shards.py --target-tokens 2000000 --n-shards 8 --output-dir toks
```

Next we compute the activations. `encode.py` runs Gemma 2 2B on the
shards, applies the dictionary, and stores the activations (at most
`--nnz` per token):

```
python scripts/text/encode.py --shard-ids 0 1 2 3 4 5 6 7 --gpu 0 --shards-dir toks --act-root acts
```

We then build the index, which stores the positions where each feature
fires. `compute_stats.py` computes the maximum activation of each
feature in the corpus. `--theta-npz` takes the JumpReLU thresholds of
the dictionary (these are set to 0 for a standard ReLU SAE):

```
RAW=acts/layer_19/width_65k/l0_63/temp_raw
python scripts/compute_stats.py --raw-dir $RAW --tok-dir toks
THETA=$(python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('google/gemma-scope-2b-pt-res', 'layer_19/width_65k/average_l0_63/params.npz'))")
python scripts/build_index.py --raw-dir $RAW --tok-dir toks --out-dir index --theta-npz $THETA
```

With the index in place, we annotate the features at a label threshold
of 0.15 (0.15 of the way between the JumpReLU threshold and the maximum
activation of the feature in the corpus), and merge the annotations into
a single folder:

```
python scripts/annotate.py --index-dir index --tok-dir toks -t 0.15 --band-exclude \
    --engine gpu --features 0 4096 --out-dir run
python scripts/merge.py --out-dir run --tok-dir toks
```

The folder `run` now has the same three files as the folders on Hugging
Face (`annotations.parquet`, `manifest.json` and `alphabet.json`), and
can be opened with `Annotations.open("run")`.

The runs in the paper use the same steps on 500M tokens (the default of
`make_shards.py`), across all features of the three GemmaScope
dictionaries.

The protein runs in the paper are an example of the edits needed for
another model, dictionary and alphabet. `scripts/protein/make_shards.py`
builds the shards from Swiss-Prot with amino acids as the alphabet,
`scripts/protein/encode.py` computes the activations of InterPLM on
ESM2-650M, and `scripts/protein/make_regions.py` with
`scripts/build_alphabet.py` adds the Swiss-Prot annotations to the
alphabet. The remaining steps are unchanged.

## Tests

Takes under a minute to run:

```
pip install -e ".[test]"
python -m pytest tests
```

## Citation

If you use the code or the annotations, please cite:

```
@inproceedings{singh2027executable,
    title={Executable annotations of SAE features},
    author={Aditya N. Singh},
    booktitle={International Conference on Learning Representations},
    year={2027},
    url={https://openreview.net/forum?id=FXK4dgnR5a},
    note={arXiv:2612.29416}
}
```

## License

The code is released under the MIT License (see `LICENSE`).
