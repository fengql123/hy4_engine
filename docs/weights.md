# The Hy4-flash weights

The engine reads the current files of [Hy4-flash-1.9bit-Metal](https://huggingface.co/fql/Hy4-flash-1.9bit-Metal), named
`hy4-flash-packed` in their manifest. The SHA-256 of `manifest.json` is
`332bb9e8b9bed863e04def94193512acc9c8a08f673a6b2b30611e22caa639c9`. The first published version has another layout and does not load.
The installer checks the manifest and each listed file. The manifest covers the following files under `pack/`.
The n-gram tables in `engram/` and the tokenizer are separate.

| Part | Files | Bytes |
|---|---:|---:|
| Routed experts | 41 | 35,060,805,952 |
| Trunk and output head | 43 | 3,408,461,952 |
| Drafter | 1 | 437,190,984 |
| Token embedding | 1 | 278,645,088 |
| Other BF16 tensors | 2 | 288,276,892 |
| Vision data (unused by the text server) | 2 | 505,516,599 |
| Total | 90 | 39,978,897,467 |

## What the kernels read

A rate of `n` bits per 16 weights costs `n / 16` bits per weight before scales, indexes and alignment.
The window width W specifies how much of the overlapping bit stream each multiplication reads.

| Part | Code | n | W | Count |
|---|---|---|---:|---:|
| Experts | QUAD | 16 through 48 in steps of 4 | 18 | 15,569 |
| Experts | PAIR | 52, 56, 60, 64, 72 | 18 | 4,260 |
| Trunk | QUAD | 40, 48 | 20 | 52, 28 |
| Trunk | PAIR | 56 | 18 | 56 |
| Trunk | PAIR | 64 | 16 | 72 |
| Trunk including the head | QTIP (SPEC1) | 80, 96 | 16 | 80, 173 |
| Drafter | PAIR | 64 | 16 | 44 |
| Embedding | QTIP (SPEC1) | 96 | 15 | 1 |

Each sparse layer has 512 slots. Across the 41 layers, 1,163 slots are masked and 19,829 hold active experts.
Of these, 9,363 keep fewer than 1,536 neurons. The gate, up and down matrices share the same retained neurons
and the same class from the layer's local table. The 41 routers use signed bytes with a float scale per 128 inputs.

## Decoding a tile

One tile represents 16 inputs by 16 outputs. Its `n / 2` little-endian 32-bit words form a ring of `16 n` bits.
Read each word from its most significant bit. A code emits `d` values per step. Starting at step `j = 0`,
take the W bits immediately before `floor((j + 1) n d / 16)`, wrapping within the tile. The first bit is the
high bit of the unsigned window value. Multiply by the class multiplier and keep the low 32 bits as `p`.

Read each masked word as two binary16 values, low half first. A sum below adds those halves and rounds once
to binary16 with ties to even.

* **QUAD** emits four halves from `p & mask0` followed by `rotl(p, rot) & mask1`.
* **PAIR** emits the sum for `p & mask0` followed by the sum for `(p << 3) & mask1`. The second mask clears
  the low three bits, so the discarded bits cannot affect the result.
* **QTIP** emits one sum from `p & mask0`.

Each consecutive group of eight values fills four inputs of one output, then the same inputs of the output
eight columns later. For group `t`, the inputs are `r, r+1, r+8, r+9` where `r = 2 (t mod 4)`.
The first output is `floor(t / 4)`.

## From tiles to products

For experts, scaling by the class power of two gives an exact integer in the range −127 to 127.
Multiplying by the class unit gives the inner weight. Gate and up share input scales and have separate row scales.
Down uses a normalized Hadamard transform across groups of 128 retained neurons. Its scales include the output gain.

For other coded matrices, multiply the values by the code factor to form the inner matrix Y in input-by-output
order. For a column vector, scale the input by `suh`, apply a normalized 128-wide Hadamard transform and multiply by the transpose of Y.
Transform the outputs in blocks of `out_had_block` and scale them by `svh`. Attention output projections first
apply their recorded signs, block permutation and 16-block input transform. The head uses five bits per weight.
A token lookup decodes a group of 128 embedding rows for the output transform.

The release includes the byte layout and constants in `FORMAT.md` and a NumPy reference in `hy4_decode.py`.

## Comparing logits

Build `make gates` in a reference checkout and the candidate. Use the same weight directory and device.
In the reference checkout run `build/words-test WEIGHTS words --capture > /path/to/words.sha256`.
In the candidate run `build/words-test WEIGHTS words /path/to/words.sha256`. Repeat with `wide` and
a separate file. The test compares the SHA-256 of all float logits at each width with that width in the
reference. It also reports how many words and top tokens differ from serial evaluation.
