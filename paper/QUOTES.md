# Quoted external numbers

Numbers the paper quotes from other works, which no FINDINGS section or CLAIMS row can hold. `paper/tex/check_tex.py`
checks a prose number on a line whose trailing comment has a `quoted <bibkey>` item against this table's Number cells
for that key, exactly as printed; the key must also be a `references.bib` entry. Each row says where the number is in
the source and when and in which version it was read. A quoted line says in its text that the numbers are quoted. From 2026-11-14 the table also holds per-scene labels (indoor or
outdoor) that a paper gives a scene; a label row's Number cell holds the label and no number, so it verifies
no number. From 2026-12-04 it also holds one code fact from OGC's public repository: its VQ function's default
seed, the Number cell holding the seed.

| Key | Number | Where in the source | Read |
|---|---|---|---|
| nagel2021white | 0.12 | Table 8 (p. 22): ResNet18, W4A8 with min-max weight initialisation, ImageNet validation accuracy (%) after PTQ, mean of three runs | 2026-11-08, arXiv 2106.08295v1 PDF |
| nagel2021white | 18.58 | Table 8 (p. 22): W4A8 with MSE weight initialisation, after PTQ | 2026-11-08, arXiv 2106.08295v1 PDF |
| nagel2021white | 69.61 | Table 8 (p. 22): W4A8 with min-max weight initialisation, after QAT | 2026-11-08, arXiv 2106.08295v1 PDF |
| nagel2021white | 69.76 | Table 8 (p. 22): W4A8 with MSE weight initialisation, after QAT | 2026-11-08, arXiv 2106.08295v1 PDF |
| chen2025efficientqat | 69.48 | Abstract: the 2-bit Llama-2-70B model's accuracy | 2026-11-08, arXiv 2407.11062v3 abstract |
| chen2025efficientqat | 72.41 | Abstract: the full-precision model's accuracy | 2026-11-08, arXiv 2407.11062v3 abstract |
| pietroszek2026only | +0.09 | Table 1, after fine-tuning, row "our matrix A_i in generalised Lloyd" (4,096 entries, size 104%): paired PSNR difference over 9 scenes; also Sec. 4.1 | 2026-11-08, arXiv 2609.28997v1 HTML |
| pietroszek2026only | 512 | Table 1, the row "our matrix, 512-entry codebook" | 2026-11-08, arXiv 2609.28997v1 HTML |
| pietroszek2026only | +0.32 | Table 1, before fine-tuning, row "our matrix, 512-entry codebook" (size 101%); also the abstract and Sec. 4.1 | 2026-11-08, arXiv 2609.28997v1 HTML |
| pietroszek2026only | +0.01 | Table 1, after fine-tuning, row "our matrix, 512-entry codebook" (size 100%); also Sec. 4.1 | 2026-11-08, arXiv 2609.28997v1 HTML |
| pietroszek2026only | 100 | Table 1, after fine-tuning, row "our matrix, 512-entry codebook": size 28.9 MB, 100% of the reproduced C3DGS's; also Sec. 4.1 ("100 % of theirs over all nine scenes") | 2026-11-08 (re-read for the equal-size sentence), arXiv 2609.28997v1 HTML |
| barron2022mipnerf360 | Indoor: room, counter, kitchen, bonsai | Table 5 (p. 17), the per-scene expansion of Table 1: the column group headed "Indoor" | 2026-11-14, arXiv 2111.12077v3 PDF |
| barron2022mipnerf360 | Outdoor: bicycle, flowers, garden, stump, treehill | Table 5 (p. 17): the column group headed "Outdoor" | 2026-11-14, arXiv 2111.12077v3 PDF |
| hedman2016scalable | indoor: PLAYROOM | Sec. 6, "Data Sets" (HAL PDF p. 8): scenes captured in "a variety of indoor environments"; "PLAYROOM: A medium-sized" ... "livingroom cluttered with toys for young children" | 2026-11-14, HAL hal-01369382v1 PDF |
| hedman2016scalable | indoor: Dr Johnson's house | Fig. 1 caption (HAL PDF p. 2): photos of "'Dr Johnson's house', London. With no wheelchair access to this floor, curators were keen to have their rooms digitized." | 2026-11-14, HAL hal-01369382v1 PDF |
| hedman2018deep | no per-scene label | Sec. 5.2, "Training data" (HAL PDF p. 9): "4 scenes from Hedman et al. [Hedman et al. 2016]"; "There are 5 indoors scenes", none named | 2026-11-14, HAL hal-01886237 PDF |
| knapitsch2017tanks | no per-scene label | Sec. 1 (p. 2): the intermediate group has "outside-looking-in camera trajectories"; Sec. 5.1 (p. 8): "Train. The train was imaged on a sunny day."; Truck is not described (training scenes, Sec. 5.3, are not named) | 2026-11-14, author PDF (vladlen.info) |
| hanson2025speedy | outdoor: train, truck | Sec. 5.1, "Datasets" (arXiv 2412.00578v1 PDF p. 7): "We also include the outdoor train and truck scenes from the Tanks & Temples dataset" | 2026-11-24, arXiv 2412.00578v1 PDF |
| hanson2025speedy | indoor: drjohnson, playroom | Sec. 5.1, "Datasets" (arXiv 2412.00578v1 PDF p. 7): "the indoor drjohnson and playroom scenes from the Deep Blending dataset" | 2026-11-24, arXiv 2412.00578v1 PDF |
| pietroszek2026ogccode | 0 | `vq.py:17` at commit 49ccae72 (github.com/moholo-founder/ogc-3dgs, public): `gram_kmeans`'s signature has `seed=0`, and `:21` makes the function's own generator from it, `torch.Generator().manual_seed(seed)`; this project's call passes no seed (`bench/gn/e4p.py:55`), so every OGC row ran at seed 0 (FINDINGS section 34; CLAIMS E29) | 2026-12-04, a local clone of the public repository at 49ccae72 (`git rev-parse HEAD`) |
