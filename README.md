# Inside models

Ten machine learning models you can look inside, each running live in the browser on your own graphics card: **[models.leonhesthaug.com](https://models.leonhesthaug.com)**. Every dot is a real number from the real model. Point at one to see what it answers to; hide part of the photo and see what changes.

See pictures: DINOv3, SigLIP 2, Qwen3-VL-Embedding, Qwen3.5, AlexNet, ResNet-50, I-JEPA, V-JEPA 2. Make pictures: growing cells, flow matching.

No framework and no build step: the models are written by hand in WebGPU, and each is checked against the original in PyTorch.

    git clone https://github.com/Leonhest/inside-models && cd inside-models
    python3 serve.py            # http://localhost:8823

The model files (6.2 GB) are not in git. The page fetches what it needs, one model at a time.

## DINOv3

- **Network**: DINOv3 ViT-B/16 running live on the GPU. Every attention value and all 36 864 neurons are dots.
- **Grouping**: the photo's 16 384 patches as dots, regrouping over the 12 blocks. Your own photo, a camera picture, or any photo with parts of the model switched off is grouped live with 4 096 patches: `js/bigrun.js` runs the model at 1024 px on the GPU, `js/groupwork.js` arranges the dots (UMAP) in a worker, about 7 s together on an M5. The groceries go through one by one at 256 px, like in the ready grouping (and a dot is 2 x 2 patches), and each block starts from the normal picture's places at its real size, so that one neuron off looks like nothing off.

| File | What it does |
| --- | --- |
| `js/engine.js` | the model itself; `tools/test.html` checks it against the original |
| `js/network.js`, `js/groups.js` | the two views |
| `js/rig.js` | camera controls |
| `js/dinopage.js` | this page; what it shares with the others is below |
| `tools/live_weights.py`, `tools/live_map.py` | weights (171 MB, 88 MB after `pack8.py`) and neuron positions (about 20 minutes, pictures in `.local/ref`) |

Another photo, about 6 minutes:

    mkdir -p .local/NAME
    .venv/bin/python tools/features.py photo.jpg .local/NAME
    .venv/bin/python tools/layout.py NAME
    .venv/bin/python tools/bake.py NAME

Then add NAME to `START`, `NAMES` in `js/photo.js` and `SPOTS` in `js/tabs.js`.

## The same on every page

Eight models look at pictures. Their pages share the layout, the photos and the rules, so they can be compared. A new model page should use these files and nothing of its own for the same job.

| | |
|---|---|
| `js/stage.js` | menu, camera, draw loop; places the scene in the free part of the window (`SHAPE` holds the size of each scene) |
| `js/photo.js` | the photo: sources, moving, zooming, Cover, pointing at patches, "what belongs with this patch" |
| `js/tabs.js`, `js/groups.js` | the tabs Network, Grouping, Groceries |
| `js/livegroups.js`, `js/bigrun.js`, `js/groupwork.js` | DINOv3's live grouping |
| `js/nets.js` | pointing, keeping, isolating and connections for DINOv3, SigLIP 2, Qwen search, I-JEPA and V-JEPA 2 |
| `js/files.js` | downloads with retries; `piece()` fetches one part of a file (a byte range), as the connections need |
| `js/picture.js` | loads a photo, and asks again when the download freezes |

Rules: pointing at a dot shows at once in the photo where it fires or looks. A click keeps it, also while the pointer stays. Pointing at a patch shows what belongs with it, and the network shows what that patch fires. Arrows step through the blocks, Escape clears. The tab and the photo follow to the next model (`#groups-moon` in the address).

- `tools/group_all.py` makes `assets/group/MODEL/PHOTO` (heavy: run it on a graphics machine, not on the Mac). `tools/shelf_all.py` makes `assets/shelf`, `tools/sheet4k.py` the sharp sheet of groceries.
- The curve on Groceries: how many of the 64 crops have the same product nearest after every block, from `tools/shelf_blocks.py MODEL` (`assets/shelf/blocks.json`). The same measure for all: the mean over the patches. The loose dot at the end is the summary a model makes itself, which is what the map shows.
- `tools/same.js` does the same steps on any page and says what differs; `tools/side.html?p=index.html~network-moon,resnet.html~network-moon` shows pages next to each other at laptop size.

## Switching parts off

DINOv3 and SigLIP 2 (`js/cuts.js`, engine part in `js/engine.js`): switch off a neuron, a head, a block's attention or neuron layer, both, or a random share of the neurons, and the model runs without them. A neuron or head that is off says 0; a layer that is off has all its heads or neurons at 0, and a block both. The constant that a layer adds to every patch (its bias) stays. The untouched model runs on the same photo, so every dot can show what changed. The bars show how alike the patches are to the untouched model after each block (cosine, after the model's last norm). With the camera on there is no comparison. Checked against PyTorch with a block, an attention layer, a neuron layer, eight heads and 30 % of the neurons off: 0.1 % apart, the same as with nothing off.

Connections, the same rule on every transformer page (`tools/links.py`, worked out once from the weights; one `links.bin` per network, next to its `range.bin`, fetched 192 bytes at a time): how much of what one head or neuron writes, another reads, through the layer norm. A neuron writes its column of the down weights times how far it moves off zero when it fires; a head writes through its output weights times how much it usually says (`tools/heads_usual.py`, a few photos, captions or clips). Readers: a neuron through its up (and gate) rows, a head through its queries, keys, values (and gate). It is the direct route only, and the same for every photo. Checked on DINOv3 by switching off one head at a time in PyTorch: the order of the heads that matter for a neuron agrees with the real change at 0.50 (0.25 from the weights alone). The 24 strongest neurons and 8 strongest heads are kept each way.

    DEV=cpu .venv/bin/python tools/links.py dino                 # seconds on the Mac
    GPU=1 python tools/heads_usual.py NAMES && python tools/links.py NAMES    # the big ones on a graphics machine (minutes); Qwen also needs tools/links_usual.py first
    python3 tools/links_check.py FILE NEURONS HEADS              # nothing points the wrong way, lists are full

ResNet and AlexNet: the features of the block before that feed one most and those of the next block it feeds most, from the weights alone (for ResNet the three layers of each block multiplied through, plus the shortcut), worked out in the page.

## Growing cells and Flow matching

`cells.html` (`js/cells.js`, `js/nca.js`) and `flow.html` (`js/flowpage.js`, `js/flow.js`) share `js/stage.js`. Both networks are our own and small. Add `?test` to either page to compare it with PyTorch.

    .venv/bin/python tools/nca_train.py earth 4000       # continues where it stopped; then nca_export.py earth
    .venv/bin/python tools/flow_train.py 16000           # continues where it stopped; then flow_export.py

`tools/train_rest.sh` finishes everything that is left, gently (`tools/gentle.py`): short bursts with rests, full speed only after three minutes without input, a pause on battery. All pages stop drawing when nothing moves (`js/rest.js`).

## AlexNet

`alexnet.html` (`js/alexnetpage.js`, `js/alexnet.js` is the model): AlexNet live in the browser (65 MB in `assets/alexnet`); `?test` compares it with PyTorch. Weights: `alexnet-owt-7be5be79.pth` from download.pytorch.org in `.local/alexnet/` (PyTorch's version, one column instead of the two of 2012). `tools/alexnet.py` exports it.

The first filters are drawn as they are. For the neurons and names of blocks 6 to 8, the photo shows which places push the number up: the slope back to what block 5 hands on, times its value there. Grouping has blocks 1 to 5 only, since later ones have no places. Groceries uses block 7.

## ResNet

`resnet.html` (`js/resnetpage.js`, `js/resnet.js`): ResNet-50 live in the browser, `?test` compares it with PyTorch. Weights: `resnet50-0676ba61.pth` from download.pytorch.org in `.local/resnet/`.

    .venv/bin/python tools/resnet_export.py      # needs torchvision

`tools/pictures.py` makes the pictures for the cells and flow matching. Final training: flow 60000 rounds, each cell picture 8000.

## Qwen live

`sees.html` (`js/seespage.js`, `js/sees.js` draws, `js/vlm.js` is the model, `js/words.js` cuts text into pieces): Qwen3.5-0.8B answering questions about a photo, live on the GPU with 8-bit weights. `?test` compares it with PyTorch, as does `tools/vlm_test.html`. Model: `Qwen/Qwen3.5-0.8B` in `.local/qwen35/` (1.75 GB, Apache 2.0).

    .venv/bin/python tools/vlm_export.py          # weights and reference numbers -> assets/vlm (890 MB)

"What made it say this?" hides 49 pieces of the photo one by one and reads the same answer again. It is a measurement, unlike attention, which often points somewhere else. The word for a patch is the nearest plain word in our alphabet to that patch's numbers after 8, 12, 15, 18 and 22 layers.

Selecting: a neuron (eyes or language), a piece of the photo, a looking wall or a memory sheet stays selected until cleared. What each shows:

- Neuron: every piece of the photo and every answer word that fires it; the plain words it pushes for (only when they stand more than 6 standard deviations out); connections by the rule above, for neurons and heads, in the saved run too.
- Piece of the photo: the eyes run again and keep its attention, head by head, and its neurons; in the language part its neurons and the six looking layers. Memory stays dark: what one piece changed there is not kept.
- The gold words above the language part: the closest word to the model's state after that layer, read with its own output layer. Early layers often give nonsense; after layer 24 it is the answer itself.

Check: `.venv/bin/python tools/vlm_inside.py` writes reference numbers from PyTorch, `tools/vlm_inside.html` compares.

## SigLIP 2

`siglip.html` (`js/siglippage.js`, `js/gemma.js` cuts text into pieces): SigLIP 2's two halves, so words can be found in the photo. They run in `js/engine.js`; `tools/sig_test.html` compares with PyTorch. Model: google/siglip2-base-patch16-224 (Apache 2.0).

    .venv/bin/python tools/sig_export.py && .venv/bin/python tools/sig_map.py && .venv/bin/python tools/sig_shelf.py

## Qwen search

`search.html` (`js/searchpage.js`, `js/embed.js` is the model): Qwen3-VL-Embedding 2B, eyes and reader, 8 bits a number (2.1 GB in `assets/emb`). 4 bits was tried: photo vectors became only 0.66-0.75 alike. `tools/emb_test.html` compares with PyTorch.

    .venv/bin/python tools/emb_export.py
    GPU=1 python tools/emb_map.py            # on a CUDA machine: neuron maps and the vectors of the 67 photos
    .venv/bin/python tools/emb_vec.py        # only the 64 groceries again, without a CUDA machine
    .venv/bin/python tools/emb_shelf.py      # where the photos lie on the map

Nearest crop is the same product: Qwen 63 of 64, DINOv3 61, SigLIP 2 63. A word fits a piece of the photo by how much closer it is than plain words such as "an object".

### Without the download

`search.html`, `siglip.html`, `ijepa.html`, `video.html` and `sees.html` open on a saved run of the model: the ready photos (one view of each product), clips, words and settings, a few MB at a time. `?live` loads the real model, for your own photos, videos, words and questions, and for covering and switching off. Connections work in both.

`index.html` runs DINOv3 live, but on a graphics card without 16-bit numbers (`shader-f16`) it opens on a saved run instead; `?saved` shows that anywhere.

What is kept is the level each dot is drawn with, in 64 steps, for every patch you can point at. `js/saved.js` reads a saved run into the same 3D view, `js/savedmodels.js` gives each one the calls its page makes to the real engine, `js/savedqwen.js` is Qwen's. For a clip, where a patch looks is kept within its own moment (22 steps) and fetched when you point at one; for another moment you see the average.

To make them again: `python3 tools/saved_keep.py`, then open `/tools/saved_make.html?page=search` (or `dino`, `siglip`, `ijepa`, `video`, `sees`) and wait for DONE. It drives the real page, so it needs nothing changed when a page gets a new photo or word.

## I-JEPA

`ijepa.html` (`js/ijepapage.js`, `js/ijepa.js` is the model): I-JEPA ViT-H/14 trained on ImageNet-22K, 16 x 16 patches of 14 px, with its guesser, 8 bits a number (670 MB in `assets/ijepa`). Only visible patches go through the eyes; the guesser fills in the rest, and each guess is painted with the four visible patches most like it.

Model: Meta's `IN22K-vit.h.14-900e.pth.tar`, CC BY-NC 4.0: **not for commercial use**. The versions on Hugging Face lack the guesser, so `tools/ijepa_fetch.py` takes the two parts out of Meta's 10 GB file (2.6 GB, in `.local/ijepa/`). `tools/ijepa.py export` compresses it, `tools/ijepa.py map` makes the neuron maps (heavy, on a GPU), `tools/ijepa_test.html` compares with PyTorch.

Groceries uses the last block (30 of 64). After block 17 it is 55; probably the last blocks are shaped for the guesser.

## V-JEPA 2

`video.html` (`js/videopage.js`, `js/video.js` is the model): V-JEPA 2 ViT-L, 16 pictures of 256 x 256 as 8 moments, 8 bits a number (400 MB in `assets/vid`). Model: facebook/vjepa2-vitl-fpc16-256-ssv2 (MIT) in `.local/vjepa2/`. `tools/vid_test.html` compares with PyTorch.

    .venv/bin/python tools/vid_ball.py && .venv/bin/python tools/vid_ball.py 640     # draws the ball clips
    .venv/bin/python tools/vid_export.py     # needs strips of 16 pictures in .local/vid/
    GPU=1 python tools/vid_map.py            # on a CUDA machine: neuron maps from 131 clips

- The watcher runs on the visible patches only, so nothing about the hidden part can leak to the guesser.
- The guess is a list of numbers, not a picture. It is painted with the mean of the four visible patches most like it.
- Queries and keys are kept for every block, so where any patch looks, in any moment, is worked out when asked for.

## Publishing

- **Pages**: Vercel serves this repository as it is and sends `assets/**/*.bin` on to the file server (`vercel.json`). `.vercelignore` keeps the tools out.
- **Smaller weights**: after an export script for DINOv3, SigLIP 2, ResNet or AlexNet, run `.venv/bin/python tools/pack8.py`. It stores them in 8 bits, with one scale for every 64 numbers; the pages turn them back into 16 bits on arrival. Every download goes through `js/files.js`: six at a time, and one that freezes is asked for again.
- **Scripts**: after changing imports or version numbers, run `python3 tools/preload.py`, so that each page fetches all its scripts at once.
- **Model files**: `python3 tools/publish.py` packs new and changed ones into a bucket and writes `worker/index.json`; then `cd worker && npx wrangler deploy`.
- On the public site, models over 200 MB (20 MB on a phone) wait for a click before they download.
- `js/own.js`: a further trained DINOv3 of your own can be added in `internal/`, on your own computer only.

## Licences

The code is MIT (`LICENSE`). The models are not ours, and are changed only in how their numbers are stored (16 or 8 bits). Texts are in `licences/`.

| Model | Licence |
| --- | --- |
| DINOv3 ViT-B/16, Meta | [DINOv3 License](licences/DINOv3.md) |
| I-JEPA ViT-H/14, Meta | [CC BY-NC 4.0](licences/I-JEPA.txt): not for commercial use |
| V-JEPA 2 ViT-L, Meta | [MIT](licences/V-JEPA-2.txt) |
| SigLIP 2 B/16, Google · Qwen3.5-0.8B and Qwen3-VL-Embedding-2B, Alibaba | [Apache 2.0](licences/Apache-2.0.txt) |
| AlexNet and ResNet-50 weights, torchvision | [BSD 3-Clause](licences/torchvision.txt) |

Photos of the Moon, the spacewalk and Earth: NASA, public domain. The grocery photos come from Smart-Checkout and the clips from Leon Hesthaug; the MIT licence does not cover them.
