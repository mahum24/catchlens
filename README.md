# CatchLens

Catch monitoring that runs on the vessel instead of in a data centre: a small network that counts fish in a frame, a second that tells nineteen species apart, and a measurement of what it costs to make both of them small enough for a boat.

The question underneath it is the one a fisheries technology company actually has to answer. Video analysis ashore is accurate and unaffordable, because every frame has to cross a satellite link that is sold by the megabyte. Analysis on the vessel is affordable and has to be proven -- on a processor with no graphics card, through spray, motion and failing light, with a model small enough to fit.

Everything below is produced by `catchlens run` and written to `reports/report.json`. This page is generated from that file.

## What the data is

Two public, Creative Commons object-detection datasets, chosen because they are different: **1,200 images of fish in water** holding 12,970 annotated fish, and **18,498 images of fish out of water on a surface** holding 18,591.

They are not two versions of one problem. A water frame carries 10.808 objects on average and the median one covers 0.19% of the frame; a surface frame carries 1.005 and the median one covers 31.4%. That is a factor of 168 in object size, and it is why the two tasks need different models rather than one model trained on both.

![the two domains](reports/domains.png)

### The published splits leak, so they are not used

Both datasets arrive with the publisher's own train, validation and test division. Every image was reduced to a 64-bit difference hash and near-identical images grouped. Requiring an exact hash match -- the strictest test available -- **34 images in the water set and 400 in the surface set turn out to have a copy of themselves on the other side of the published split.**

That is enough to make a score on the published test set meaningless, so this project cuts its own splits by hash group instead, at a two-bit threshold, and never uses the published division. The full threshold sweep is in the report; grouping is single-linkage, so the looser rows chain and should be read as an upper bound rather than a count.

## Counting a haul

A 101,982-parameter network with two heads: a heatmap saying where the fish are, and a separate head reading the whole frame to say how many. They are separate because at a quarter resolution two touching fish share a cell, so counting peaks undercounts a crowded frame -- exactly the frame that matters.

| method | count error (fish/frame) | point F1 | count bias |
| --- | --- | --- | --- |
| the training mean | 8.318 | 0 | -0.5028 |
| difference of Gaussians | 9.682 | 0.0379 | -9.654 |
| the network | 3.518 | 0.4092 | -0.6751 |
| the labels themselves | 0 | 0.9588 | 0 |

The network's count error is **3.5182 fish per frame against 8.3184 for the best rule**, a 4.80 fish improvement.

The last row is not a model. It is the labels themselves, put through the same peak finder and the same scoring code, and it is there because the representation has a ceiling: at a quarter resolution a perfect answer still only scores a point F1 of 0.9588. The network reaches 43% of what is available rather than of 1.0, and reporting it against 1.0 would have flattered it.

![counting](reports/counting.png)

**It did not learn what a fish is.** Shown 400 frames from the other domain, where the true count is 1.015, it answers 17.545 on average. A counter trained on one visual domain is a counter for that domain, which is the single most important thing to know before putting one on a boat.

## Telling the species apart

A 327,839-parameter classifier over nineteen species. Reported as balanced accuracy as well as accuracy, because the rarest species here appears a tenth as often as the commonest and plain accuracy can be bought by ignoring it.

| method | accuracy | balanced accuracy | worst class recall |
| --- | --- | --- | --- |
| the commonest species | 0.1107 | 0.0526 | 0 |
| colour and gradient statistics | 0.5697 | 0.5759 | 0.1514 |
| the network | 0.9847 | 0.9829 | 0.8964 |

![species](reports/species.png)

## What the sea costs

Ten simulated conditions, each at two strengths: motion blur from the vessel pitching, low light, the green cast of coastal water, spray on the housing, and the compression a narrow link forces. They are simulations, and the project says so rather than claiming they are sea trials.

The species classifier falls from **0.9865 balanced accuracy on clean frames to 0.0449 under green water at strength 0.55** -- its worst condition.

![weather](reports/weather.png)

Training the counter through the same conditions rather than on clean frames changes its mean count error across them from **8.61 to 6.16 fish per frame**.

## Making it fit on the boat

Four reductions, each measured three ways at once -- how well it scores, how large it is, and how long one frame takes on a single thread of Intel(R) Core(TM) i7-8569U CPU @ 2.80GHz (x86_64) with the x86 backend.

| variant | MB | ms/frame | balanced accuracy | size vs trained | speed vs trained |
| --- | --- | --- | --- | --- | --- |
| trained model | 1.368 | 3.041 | 0.9865 | 1 | 1 |
| int8 | 0.3657 | 5.052 | 0.9851 | 0.267 | 0.602 |
| pruned | 0.5316 | 1.794 | 0.9492 | 0.388 | 1.695 |
| distilled | 0.4559 | 1.777 | 0.899 | 0.333 | 1.711 |
| half resolution | 1.368 | 1.181 | 0.591 | 1 | 2.575 |

![the trade-off](reports/edge.png)

**Quantisation is a storage saving. Whether it is a speed saving depends on the model.** Eight-bit weights take the classifier from 1.3684 MB to 0.3657 MB -- 3.7 times smaller -- and run it at 0.60 times the speed of the float model.

On the counter the same reduction gives 3.3 times smaller at 1.03 times the speed. So the two models, quantised the same way on the same processor with the same backend, land in different places: one is slower and one is not. Neither is a speed win. Anyone who assumes int8 means quicker has to measure it, on the processor they are shipping and on the model they are shipping.

The smallest variant is **int8** at 0.3657 MB; the fastest is **half resolution** at 1.181 ms per frame.

### Does making it smaller make it more fragile?

The question the trade-off tables leave out. A variant that gives up one point of accuracy on clean frames and ten on wet ones has saved the company nothing.

| variant | clean balanced accuracy | balanced accuracy lost | share kept, mean | share kept, worst condition |
| --- | --- | --- | --- | --- |
| trained model | 0.986 | 0.4341 | 0.5597 | 0.0486 |
| int8 | 0.986 | 0.4418 | 0.5519 | 0.0537 |
| pruned | 0.958 | 0.4442 | 0.5363 | 0.0763 |
| distilled | 0.8943 | 0.403 | 0.5494 | 0.0588 |
| half resolution | 0.5859 | 0.2051 | 0.6499 | 0.119 |

Fragility is ranked by the **share of clean performance still standing**, not by how much was lost. Ranking by loss would put the weakest variant first, because a model that scores little on clean frames has little left to lose -- which is how the half-resolution variant came out looking like the robust one on the first run.

The full model keeps 56% of its clean balanced accuracy on average across the ten conditions. Measurably more fragile than it, by more than the 0.02 margin treated as meaningful: **pruned**, which keeps 0.023 less.

![fragility](reports/fragility.png)

## What it saves on the thing the company pays for

A frame encodes to 15.3 kB at quality 75, measured rather than assumed. A detection record -- when, how many, what, how sure, where -- is 113 bytes.

| frames holding fish | stream everything (MB/day) | clip on trigger (MB/day) | analyse on board (MB/day) | saving |
| --- | --- | --- | --- | --- |
| 0.01 | 661.1 | 66.11 | 0.04882 | 1.354e+04 |
| 0.05 | 661.1 | 330.6 | 0.2441 | 2709 |
| 0.2 | 661.1 | 661.1 | 0.9763 | 677.1 |
| 0.5 | 661.1 | 661.1 | 2.441 | 270.9 |
| 1 | 661.1 | 661.1 | 4.882 | 135.4 |

At a busy deck -- a fifth of frames holding fish -- on-board analysis sends **0.97632 MB a day against 661 MB**, a factor of 677. Sending a clip on each trigger, the obvious middle option, stops helping at all once the deck is busy: ten-second clips at any real trigger rate saturate the day.

No airtime price is invented here. Satellite capacity is sold under commercial terms the company knows and this project does not, so cost is swept across a wide range of pounds per megabyte and the company substitutes its own figure.

![bandwidth](reports/bandwidth.png)

On one thread the full counter runs at 14.343 ms per frame, which is 1.4% of a one-frame-per-second budget and allows up to 69.72 frames per second on a single core.

## Running it

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e '.[deep,dev]'
catchlens fetch     # downloads both datasets
pytest -q           # the tests
catchlens run       # every experiment, writes reports/report.json
python scripts/make_charts.py
python scripts/make_readme.py
```

`scripts/run_all.sh` does all of it in order. The full run took 115 minutes on Intel(R) Core(TM) i7-8569U CPU @ 2.80GHz (x86_64).

## What is not claimed

- The surface images are a fish market, not a vessel deck. They stand in for the out-of-water, overhead view a catch camera gets, and they are used to measure the size of the domain gap, never to claim performance at sea.
- The ten conditions are simulated. They are a way of asking which failure a model is least ready for, not a substitute for a sea trial.
- Latency is measured on a laptop processor on one thread, which is a stand-in for a single-board computer, not the same thing. The report records the machine and the backend so the figures can be reproduced or replaced.
- The occupancy of a real deck camera is unknown and is swept rather than guessed; a dataset of fish photographs cannot settle it.

## Sources

- **water** -- `Francesco/peixos-fish`, Creative Commons (declared 'cc' on the dataset card). A Roboflow Universe project redistributed on the Hugging Face Hub. Category 0 is a Roboflow placeholder supercategory and carries no real boxes, so it is dropped on load.
- **deck** -- `Francesco/fish-market-ggjso`, Creative Commons (declared 'cc' on the dataset card). Fish laid out on a market surface. Not vessel footage, and this project does not pretend it is: it is the closest public stand-in for the out-of-water, overhead, artificially lit view a catch camera gets, and it is used only to measure the size of the domain gap, never to claim performance at sea.

Looked at and not used:

- `mieraehh/5_Malaysian_Fish_Species_in_Turbid_Water` -- No licence declared on the dataset card. Turbid-water imagery would have been the better robustness domain, but an undeclared licence is not a licence.
- `Francesco/underwater-objects-5v7p8` -- Mixed underwater objects rather than fish; the class list does not support a catch-counting task.
- `fishnet.ai` -- Genuine electronic-monitoring footage from fishing vessels, which is exactly the right domain, but access is by request rather than open download, so it cannot be part of a pipeline anyone can re-run.
- `DeepFish (alzayats.github.io/DeepFish)` -- Habitat-level classification and segmentation rather than instance boxes, and a single-archive download in the gigabytes.
