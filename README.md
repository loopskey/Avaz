# Avaz

A beginner-friendly toolkit for detecting the dastgāh (e.g., Shur, Segah, Mahur) of Iranian traditional music using the [MICM dataset](https://github.com/mir-dataset/micm).

The repository provides:

- Utilities for loading MICM metadata and managing train/test splits.
- Feature extraction helpers built on top of `librosa` for MFCC, chroma, spectral statistics, and more.
- An opinionated SVM training pipeline with optional hyperparameter search.
- A ready-to-run command-line script for end-to-end training.

## Getting started

1. **Create a virtual environment and install dependencies**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Download the MICM dataset**

   The dataset repository includes a `metadata.csv` file containing columns such as `filename` and `dastgah`. Clone or download the dataset locally and note the paths to the audio directory and metadata CSV.

3. **Extract features and train the baseline model**

   ```bash
   python -m avaz.scripts.train_baseline \
       /path/to/micm/audio \
       /path/to/micm/metadata.csv \
       outputs/experiment-1
   ```

   The script will:

   - Validate the dataset paths.
   - Create stratified train/test splits.
   - Extract spectral, chroma, and MFCC statistics.
   - Train an SVM classifier (optionally with `--grid-search`).
   - Save the trained model and evaluation artifacts to the output directory.

4. **Review the results**

   Inspect the generated files inside the output directory:

   - `train_features.csv` / `test_features.csv` – Aggregated audio features.
   - `dastgah_classifier.joblib` – Serialized scikit-learn pipeline.
   - `test_report.csv` – Precision/recall/F1 metrics per dastgāh on the evaluation split.
   - `test_confusion_matrix.csv` – Confusion matrix using dastgāh labels for the evaluation split.
   - `training_summary.json` – Convenience file with the artifact locations.
     - Includes the name of the evaluation split used to produce the metrics.

## Next steps

- Experiment with different feature settings (e.g., clip duration, number of MFCCs) by passing additional CLI arguments.
- Extend the pipeline with cross-validation via `avaz.dataset.kfold_split`.
- Replace the SVM with a neural network or CNN by adapting `avaz/training.py`.

## License

This project is provided for educational purposes. Verify the licensing terms of the MICM dataset before redistributing audio excerpts or trained models.
