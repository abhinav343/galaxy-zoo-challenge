# Galaxy Zoo: The Galaxy Challenge

Volunteers on Galaxy Zoo looked at pictures of galaxies and answered up to 11 questions about each one. Is it smooth? Does it have a bar? How many spiral arms? The [Kaggle contest](https://www.kaggle.com/competitions/galaxy-zoo-the-galaxy-challenge) asks for the share of volunteers behind each of 37 answers, from the image alone. The score is the root mean squared error, so lower is better.

The contest ended in 2014, but Kaggle still scores late entries. I wanted to see whether I could get below the winning score with networks trained from scratch.

**My late entry scored 0.07480. The 2014 winner scored 0.07491.**

| Kaggle private score | |
|---|---|
| This entry (27 December 2026) | **0.07480** |
| 1st place, 2014 | 0.07491 |
| 2nd place, 2014 | 0.07752 |
| 3rd place, 2014 | 0.07869 |

That is a gap of 0.15%, so I read it as matching the winner, not beating them clearly. Late entries don't get a rank. I also had network designs and GPUs that didn't exist in 2014. I made one submission, and its public score was 0.07460.

## How it works

1. **The question tree is part of the output.** Which questions a volunteer sees depends on earlier answers. The network predicts the answers to each question, then multiplies them by the chance of reaching that question. Its predictions always add up the way the real votes do, and training minimises the contest score directly.
2. **No outside data.** The contest rules don't allow it, so the networks start from random weights, not from ImageNet.
3. **Galaxies have no right way up.** Each training image gets a random rotation, flip, zoom, shift and colour change, done in one step on the GPU. Predictions are averaged over 12 rotated and mirrored views.
4. **Two stages.** Stage 1 trains two networks on the labelled images. Stage 2 trains two new ones, adding stage 1's predictions for the unlabelled test images as extra examples.
5. **A weighted average** of the four networks makes the final entry.

## What each network scored

I held out 6,158 labelled galaxies (10%) and never trained on them. The blend weights are fitted on these too, so blend scores are cross-fitted: each part is scored with weights fitted on the other parts.

| | Stage | Hold-out error | Weight in the blend |
|---|---|---|---|
| ResNet-50d | 1 | 0.07577 | 0.25 |
| EfficientNetV2-S | 1 | 0.07801 | 0.10 |
| ResNet-50d | 2 | 0.07530 | 0.54 |
| EfficientNetV2-S | 2 | 0.07677 | 0.11 |
| Stage 1 blend | | 0.07537 | |
| **Final blend** | | **0.07517** | |

Giving every galaxy the average answer scores 0.16375. I made all decisions from the hold-out and the training curves, not from the leaderboard.

![Hold-out error during training for both networks and both stages](docs/training.png)

## What went wrong

**The first full run crashed at the last step.** EfficientNet returned no valid prediction for 320 of about 86,000 images. To save time the networks run in 16-bit arithmetic, which can't hold numbers above 65,504. All 320 images went past that somewhere inside the network. None of the 200 normal images I compared did. I recomputed those images in 32 bits, and the code now does this by itself.

**EfficientNet kept getting worse mid-training in stage 1**, which is the jagged blue line above. In stage 2 I cut its learning rate to a third and the curve got much smoother. Stage 2 also had more training images, so I can't say how much of that came from the learning rate.

## Limits

- I trained each network once, so I don't know how much the results would move with a different random start.
- The hold-out score is uncertain by about 0.0004 just from which galaxies are in it. That is larger than my lead over first place.
- The labels are what volunteers voted, not a galaxy's true shape.

## Running it

The two training runs took about 6.8 hours on Kaggle's free pair of T4 GPUs. You need a Kaggle account that has joined the contest, and the [Kaggle command line tool](https://github.com/Kaggle/kaggle-api). The contest data is not in this repository.

```bash
export KAGGLE_USERNAME=your-name
python build.py smoke  && bash run.sh smoke     # a few minutes on a CPU, made-up images
python build.py train  && bash run.sh train     # stage 1
python build.py stage2 && bash run.sh stage2    # stage 2 and the final submission.csv
```

- `gz.py` is the whole pipeline: data, networks, training, blending, and checks that run at the start of every run.
- `build.py` holds the settings of each run and turns them into private Kaggle notebooks.
- `scores.py` recomputes the hold-out table and the chart from the downloaded outputs. It needs numpy, pandas, scipy and matplotlib.
- `results/` has the scores and the full training curves.

My own stage 2 read stage 1's predictions from the repair step (`build.py rescue`), because my stage 1 ran before the 16-bit fix. With the fix in place, stage 2 can read them straight from stage 1. I tested that route on made-up images only.

## Credits

Images and labels come from [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo/) and its volunteers, through the Kaggle contest. The network designs are from [timm](https://github.com/huggingface/pytorch-image-models).
