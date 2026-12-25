# Dialogue Summarization with BART

Fine-tuning `facebook/bart-large-cnn` to turn chat conversations into short summaries. The base model was trained on news articles, so this adapts it to dialogue.

## Status

Training finished and the model writes readable summaries. **It has not been scored with ROUGE yet**, so I can't say how much it improves on the base model. That is the next step.

## Data

[SAMSum](https://huggingface.co/datasets/samsum): messenger-style conversations with human-written summaries.

| Split | Conversations |
|---|---|
| Train | 14,732 |
| Validation | 818 |
| Test | 819 |

## How it works

1. **Explore** the length of the dialogues and summaries.
2. **Tokenize** dialogues and summaries, cutting off at 1,024 tokens.
3. **Fine-tune** with the Hugging Face `Trainer`.
4. **Generate** with beam search (8 beams, length penalty 0.8, up to 128 tokens).

| Setting | Value |
|---|---|
| Epochs | 2 |
| Batch size | 4, with 16 gradient accumulation steps (effective 64) |
| Warmup steps | 500 |
| Weight decay | 0.01 |
| Training steps | 460 |
| Training time | about 1 hour on a Colab GPU |

## Example

I gave it a short conversation between two people who enjoy each other's company. It wrote:

> Person 1 and Person 2 love spending time with each other. They feel lucky to have each other in their lives and can't imagine their lives without each other's company. They are very fond of each other and love seeing each other happy and making each other laugh.

## Limitations and next steps

- **No validation loss was recorded.** Evaluation was set to run every 500 steps, but training ended at step 460.
- **The warmup was too long.** It was set to 500 steps, so the learning rate was still rising when training ended.
- **The logged training loss (21.79) should not be read as a normal per-batch loss.** It may be summed over the 16 accumulation steps; I have not confirmed this.
- Next: evaluate every epoch, shorten the warmup, and compare ROUGE on the test split before and after fine-tuning.

## Run it

Open `Summarization_fine_tuning_with_BART.ipynb` in Google Colab with a GPU.

1. Run the install cell, then run the notebook from the top.
2. Before the first `pipe(hey)` cell, add `pipe = pipeline("summarization", model="facebook/bart-large-cnn")`.
3. On recent versions of `transformers`, change `evaluation_strategy` to `eval_strategy` and `tokenizer=` in `Trainer` to `processing_class=`.
4. If the `samsum` dataset no longer loads by that name, use a copy from the Hugging Face Hub.

The trained weights are not in this repo.

**Built with:** Python, PyTorch, Hugging Face Transformers, Datasets
