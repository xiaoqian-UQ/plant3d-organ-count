# Labelling guide: <crop> <organ A> / <organ B> candidate crops

Copy this file to `<labelling round>/review/LABELING_GUIDE.md` and fill in the <...> parts. It is read by people and,
if you use it, by `label_with_api.py`. `LABELING_GUIDE_chickpea.md` is a complete example.

Each `review/sheet_XXX.jpg` holds up to 48 crops (8 columns x 6 rows, read row by row, left to right).
`review/sheet_XXX.txt` lists the crop ids in the same order (line 1 = top-left crop).
Each crop is centred on one YOLO detection, drawn as a **red box**. The caption reads `id  model-class  score`.
The model class is often wrong. Judge only what is inside the red box.

## Labels (one per crop; letters = classes.json)
- **<A letter> = <organ A>.** <what it looks like: shape, colour, size range, developmental stages that count>
- **<B letter> = <organ B>.** <...; say explicitly which borderline stages belong here (e.g. closed buds)>
- **N = neither.** <the things the model confuses with the organs: leaves of some genotypes, stems, stakes, labels,
  pot, soil, turntable, background ...>
- **? = cannot tell.** Too blurred, small or occluded to decide. Use sparingly; these objects are ignored in training.

## Key distinctions
- <organ A vs the most common look-alike>
- <organ B vs the most common look-alike>
- <A vs B, if they can be confused; who decides unclear cases>
- **Duplicates.** If the same object appears in two crops, label both by what they show; duplicates are removed later.
- **Box on part of an object.** Label by the object the box mainly covers.

## Reference images (optional)
- `review/reference_<organ>.jpg`: sheets of manually labelled examples of each class.

## Output
A CSV `review/labels_<name>.csv` with header `id,label`, one row per id of every assigned sheet. Every id listed in the
sheet's .txt file must appear exactly once. Labels must be one of the letters above, N or ?.
