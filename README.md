# RWC-Pop chord features (MERT, 256-d)

Frame-level audio features and chord labels for the 100 songs of the
**RWC Popular Music** collection, ready for training and evaluating chord
recognition models without handling the audio.

- 100 songs, 242,117 frames at 10 frames per second (0.1 s each)
- 256-dimensional features per frame: MERT-v1-95M embeddings reduced by PCA
- One label per frame from **25 chord classes**: 12 roots × major/minor, plus `N` (no chord)
- Section labels (intro, verse, chorus, …) and song metadata included
- No audio included

## Download

All files are attached to the [v1.0 release](https://github.com/SoshanW/rwc-pop-chord-features/releases/tag/v1.0):

| File | Size | Contents |
|---|---:|---|
| `rwc_pop_chords_mert256.npz` | 117 MB | features, chord labels, song boundaries, section index, PCA matrix |
| `sections.json` | 62 KB | start, end and label of every section in every song |
| `metadata_rwc_p.csv` | 14 KB | title, artist, singer, instruments, tempo, duration |
| `SHA256SUMS` | <1 KB | checksums of the three files above |

Download, verify and load in Python:

```python
import hashlib, urllib.request
from pathlib import Path
import numpy as np

BASE = "https://github.com/SoshanW/rwc-pop-chord-features/releases/download/v1.0/"
FILES = ["rwc_pop_chords_mert256.npz", "sections.json", "metadata_rwc_p.csv", "SHA256SUMS"]
data = Path("data")
data.mkdir(exist_ok=True)
for name in FILES:
    if not (data / name).exists():
        urllib.request.urlretrieve(BASE + name, data / name)

for line in (data / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ")
    assert hashlib.sha256((data / name).read_bytes()).hexdigest() == digest, f"{name} is corrupted"

d = np.load(data / "rwc_pop_chords_mert256.npz")
X, y, offsets = d["X"].astype(np.float32), d["y"], d["offsets"]
i = 0                                    # first song
Xs, ys = X[offsets[i]:offsets[i + 1]], y[offsets[i]:offsets[i + 1]]
print(d["song_ids"][i], Xs.shape, d["class_names"][ys[:5]])
```

## Arrays in `rwc_pop_chords_mert256.npz`

| Key | Shape | Type | Meaning |
|---|---|---|---|
| `X` | (242117, 256) | float16 | features, all songs concatenated in `song_ids` order |
| `y` | (242117,) | int8 | chord class of each frame (see encoding below) |
| `offsets` | (101,) | int64 | song `i` is frames `offsets[i]` to `offsets[i+1]` |
| `song_ids` | (100,) | str | `RWC_P001` … `RWC_P100` |
| `section_index` | (242117,) | int16 | index into that song's list in `sections.json`; -1 = no section |
| `class_names` | (25,) | str | `N`, `C:maj`, `C:min`, `C#:maj`, … `B:min` |
| `pca_mean`, `pca_components` | (768,), (256, 768) | float32 | project new 768-d MERT features: `(f - pca_mean) @ pca_components.T` |
| `pca_explained_variance_ratio` | (768,) | float32 | variance share of every principal component |
| `frame_rate` | () | float32 | 10.0 |

**Chord encoding.** `0` = `N`; otherwise `1 + 2 × root + quality`, where root
0–11 is C, C#, D, Eb, E, F, F#, G, Ab, A, Bb, B and quality is 0 for major,
1 for minor.

## How it was made

These are the modifications to the original material, as required by CC BY-NC 4.0:

1. Audio → mono, 24 kHz → frozen MERT-v1-95M; the 13 hidden layers are averaged
   (768-d at 75 Hz) and mean-pooled onto a 10 Hz frame grid.
2. 768-d → 256-d by PCA, keeping 96.0% of the variance. PCA is unsupervised
   (it never sees labels) and was fitted once on all frames of all songs.
3. Chord labels (Harte syntax, 445 distinct labels) reduced to root + major/minor,
   or `N`; inversions and added tones dropped, quality decided by the third. Each
   frame takes the chord active at its centre time.
4. Section times converted from centiseconds to seconds.

## Things to know

- **Split by song, not by frame.** Neighbouring frames are nearly identical, so
  put whole songs in either the training or the test set.
- **PCA was fitted on all songs.** It uses no labels, but strictly speaking the
  test songs influenced the projection. A quick check found no measurable effect
  on accuracy (logistic regression: 47.2% on the original 768-d features vs
  47.0% on this pack, same song split).
- **Scope.** All songs are Japanese pop recorded for research, and the
  major/minor vocabulary is a simplification of Western harmony.

## Sources and licence

- RWC Music Database (RWC 2.0) audio: M. Goto, S. Balke and M. Müller, Zenodo,
  [doi:10.5281/zenodo.17177919](https://doi.org/10.5281/zenodo.17177919), CC BY-NC 4.0
- Chord labels and metadata: [rwc-music/rwc-annotations](https://github.com/rwc-music/rwc-annotations)
  (commit `0a1a6c31dbe73a7f5d44f7caef8cd0999402a4c2`), CC BY-NC 4.0
- Section labels (AIST Annotation): [rwc-music/rwc-annotations-archive](https://github.com/rwc-music/rwc-annotations-archive)
  (commit `994499597853664890b517711f97df9f47c0358a`), CC BY-NC 4.0
- Goto, M., Hashiguchi, H., Nishimura, T. and Oka, R. (2002). RWC Music Database:
  Popular, Classical, and Jazz Music Databases. *ISMIR*.
- Goto, M. (2006). AIST Annotation for the RWC Music Database. *ISMIR*.
- Li, Y. et al. (2024). MERT: Acoustic Music Understanding Model with Large-Scale
  Self-supervised Training. *ICLR*.

This derived dataset is shared under the same licence,
**[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** (full text in
`LICENSE`): non-commercial use only, with credit to the sources above.
