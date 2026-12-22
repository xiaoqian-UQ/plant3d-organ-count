# Fine-tuning the detector

Labelling is done on *candidates*: low-confidence detections of the current model on a few selected images. Every
candidate is labelled as one of your classes, N (neither: becomes a hard negative) or ? (cannot tell: ignored).
This is fast (a crop sheet of 48 candidates takes a minute), and the model learns exactly the mistakes it makes.
The polygons come from the model's masks, so objects that the model misses entirely are not added — lower the
candidate confidence or add a manual annotation round if recall is the problem.

All tools work in one labelling-round folder (`FT_ROOT`, default: current directory); see `detection/finetune/ftcommon.py`.

```bash
cd detection/finetune
export FT_ROOT=/data/labels_round1 FT_IDX0=0          # later rounds: new folder, FT_IDX0=20, 40, ...
mkdir -p $FT_ROOT/review
cp templates/classes_chickpea.json $FT_ROOT/classes.json                 # edit: one entry per class (letter, name, colour)
cp templates/LABELING_GUIDE_template.md $FT_ROOT/review/LABELING_GUIDE.md # edit: what each class looks like

# 1. choose images: plants where the current model is wrong / new genotypes; k images per plant
python select_images.py --plants plants_to_label.tsv --dataset /data/dataset --pred-root /data/results/yolo_{set}

# 2. candidates = detections of the current model at low confidence
python ../predict_yolo.py --image-root $FT_ROOT/images --output $FT_ROOT/candidates --confidence 0.1 \
    --checkpoint ../../weights/chickpea_ft1.pt --skip-visualizations

# 3. crop sheets for labelling: review/sheet_XXX.jpg + .txt (ids in grid order)
python make_sheets.py review

# 4. label -> review/labels_<name>.csv (id,label). By hand, and/or pre-label with the Claude API (your own key;
#    images are sent to the API) and check:
python label_with_api.py submit && python label_with_api.py collect          # -> review/labels_api.csv
python merge_labels.py review/labels_api.csv review/labels_alice.csv         # later files override earlier ones
python make_sheets.py check labels_merged.csv                                # check/<label>_XXX.jpg + whole-image overviews
python zoom.py 07-023 07-024                                                 # close-ups of doubtful ids
#    write corrections as "<id> <label>" lines into corrections.txt, then
python apply_corrections.py                                                  # -> labels_final.csv

# 5. tiles + lists; whole plants for validation; optionally add the previous training set
python build_dataset.py --out /data/ft_dataset --round $FT_ROOT:new:0 --val-plants "ACC1/plantA,ACC2/plantB" \
    [--base-train old_train.txt --base-val old_val.txt]

# 6. train from the current weights (GPU), compare old and new weights on the validation tiles
python train.py --weights ../../weights/chickpea_ft1.pt --data /data/ft_dataset/data_val.yaml --name ft_round1
```

Then re-run detection with the new weights and **re-tune the counting parameters** (score thresholds change with
every model): `counting/tune_global.py` or `count3d.py tune`.

Notes from the chickpea work
- Round 1 (16 training + 4 validation images of 11 plants) removed most leaf false positives of two genotypes
  (pale-yellow and red leaflets); a second round (20 more images) did not improve counting further.
- New tiles were listed twice (`--repeat 2`) next to the original training tiles; training: AdamW, lr0 3e-4,
  40 epochs, patience 15, batch 16, 1024 px, the original augmentation.
- Bud vs young pod was the hardest decision; the guide asks for `?` when unsure and an expert decided those.
- Validation of ~1 500 tiles needed > 64 GB of RAM.
