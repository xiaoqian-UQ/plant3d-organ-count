# Labelling guide: chickpea pod / flower candidate crops

Each `review/sheet_XXX.jpg` holds up to 48 crops (8 columns x 6 rows, read row by row, left to right).
`review/sheet_XXX.txt` lists the crop ids in the same order (line 1 = top-left crop).
Each crop is centred on one YOLO detection, drawn as a **red box**. The caption reads `id  model-class (P/F)  score`.
The model class is often wrong. Judge only what is inside the red box.

## Labels (one per crop)
- **P = pod.** An inflated, smooth, oval or almond-shaped seed pod, light green (yellow or straw when ripening), often finely hairy, with a short pointed beak.
  - Any size counts, including a small young pod with the dried flower still on its tip.
  - A pod that is partly hidden, or only partly inside the box, is still P, as long as the box is mainly on the pod.
- **F = flower**, following the original training labels (see `review/reference_flower.jpg`):
  - an open or wilting pink, purple or white flower;
  - a **closed flower bud**: a small green or pinkish elongated bud with pointed sepals (calyx), often on a thin stalk.
- **N = not a pod and not a flower.**
  - Leaflets of any colour: green, pale yellow, yellow-green, red or brown, including flat, serrated or folded leaflets and leaflets that look shiny or pale.
  - Stems, the blue stake, green tie wire, the pot and its rim, soil.
  - The turntable and its black/white markers, the metal bench bars, the black padding area, the wall/background, fallen or dry leaves.
- **? = cannot tell.** The crop is too blurred, too small, or too occluded to decide. Use sparingly.

## Key distinctions
- **Leaflet vs pod.** A leaflet is flat with a **serrated (toothed) edge** and attaches along a leaf midrib with other leaflets in pairs. A pod is **inflated/3-D, smooth-edged**, and hangs on its own short stalk.
  - Pale yellow or yellow-green leaflets in some genotypes are NOT pods.
- **Red/brown leaflet vs flower.** Red-brown young leaflets are still toothed leaflets, so N. Flowers have rounded petals (pink/purple/white) or a bud with sepals.
- **Young pod vs flower bud** (confirmed hard by the plant expert).
  - A bud is closed and pointed. Its sepals enclose the petals, and it often shows a pink or white petal tip. It has no dried petals.
  - A young pod is a small swollen green body. It is often still covered by, or carrying, a **dried / withered brown or papery flower** at its tip or base.
  - If you cannot decide between bud and young pod, use **?**. The expert will decide these.
- **Duplicates.** If the same object appears in two crops, label both by what they show (both P, say). Duplicates are removed later.
- **Box on part of an object.** Label by the object the box mainly covers.

## Reference images
- `review/reference_pod.jpg` (optional): example sheet of manual pod labels.
- `review/reference_flower.jpg` (optional): example sheet of manual flower labels. Note the many green closed buds.

## Second look
For crops that are hard to judge, run `python zoom.py <id> [<id> ...]` (in the labelling-round folder) and look at
`review/zoom/<id>.jpg`: 640 px with wider context.

## Output
A CSV with header `id,label`, one row per id of every assigned sheet. Every id listed in the sheet's .txt file must appear exactly once. Labels must be one of P F N ?.
