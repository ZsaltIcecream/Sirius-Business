# Sirius Business - Star Lightcurve Classifier

Sirius Business is a model trainer for 1D convolutional neural networks that classifies Kepler light curves into three distinct classes: eclipsing binaries, pulsators, and quiet (quiet $\notin$ eclipsing Binary, Pulsators). The pipeline builds its own labeled dataset from public catalogs, downloads the light curves, processes the data, and trains the CNN on the processed curves. 

TLDR Results: A model with ~90% test accuracy was consistently achieved (0.897 $\pm$ 0.013). Model was created using a class balanced random sample of 2820 stars, 1974 used for training and 423 used for each testing and validation (70 - 15 - 15). Parameters such as temperature and periods were tweaked to improve classification results, however a key limitation to the model is that brightness was not controlled for which could lead to over-optimistic results.

![Training confusion matrix](images/training_confusion_matrix.png)

## How it Works

### Part 1 - Build Dataset (build_dataset.py)

The dataset and labels come from three VizieR catalogs, sample size can be configured within the file, there are filter queries defined at the top of the file for each catalog, these can be modified or removed to broaden or decrease dataset space.

| Class(labels) | Catalog | Filter |
| --- | --- | --- | 
| Eclipsing binary (0) | Kirk et al. 2016, Kepler Eclipsing Binary Catalog (J/AJ/151/68) | period < 45 days |
| Quiet (1) | Huber et al. 2014, revised Kepler stellar properties (J/ApJS/211/2) | 3.5 ≤ log g ≤ 5, and excluded stars from the other catalogs |
| Pulsator (2) | Murphy et al. 2019, Gaia-derived luminosities of Kepler A/F stars (J/MNRAS/485/2380) | classified δ Scuti (dSct == 1) |

Catalogs are cached locally to disk after their first download at /data/catalog_cache/ as VizieR can be unstable.

### Part 2 - Data Preprocessing (process_dataset.py)

Each star has its first available Kepler light curve downloaded using Lightkurve (~1 hour per 2000) and processed:

1. NaNs removed and clipping of upper outliers (default - 5σ), then flattened with Savitzky-Golay filter (default - 101 cadences)
2. Finding an optimal period using both a Lomb-Scargle Periodogram and a box least squares search.
3. fold the light curves in three different ways, at the LS period, LS * 2 period, and BLS * 2 period. These folds are binned to 1000 points and normalized to have zero mean and a unit variance.

After the preprocessing, we have an array of shape (N, 3, 1000) alongside a metadata file which can be used for further info on each star.

### Part 3 - Model (train_model.ipynb)

The model trains a 1D CNN feature extractor, it takes in the 3 channel folded curve. I used PyTorch's Adam (lr 1e-3, weight decay 1e-4), with batch size 16, for 50 epochs. Training beyond 75-100 epochs resulted in overfitting, therefore a lower bound was used.

## Results

The numbers below are 3 class recall accuracy with 940 stars per class, 1974 for training, 423 for validation, and 423 for testing. As well, some independent tests were run on different configurations/models to compare accuracies and impact. 

| Model | Test accuracy |
| --- | --- |
| Final CNN, 3 channels (5 seed average) | 0.897 $\pm$ 0.013|
| Random notebook run | 0.89 |
| Random forest, temperature + period | 0.843 $\pm$ 0.010|
| Random forest, brightness only | ~0.47 |
| CNN, 1 channel (LS) | 0.850 |
| CNN, 2 channel (LS, LS * 2) | 0.861 |
| CNN, 2 channel (LS, BLS * 2) | 0.888 |

Using the best model saved from the 3 channel model, an accuracy of 0.903 was achieved on the full set of data (contains ~25% of training/test/validation). This served as a sanity check that the model learned the general patterns of classes and not just fitted to the training/test sets. 

![Full confusion matrix](images/overall_confusion_matrix.png)

## Interesting Finds

- Quiet stars were the highest accuracy category in the full dataset, this is suspected due to quiet stars being the catch-all category. Another possibility is that due to lightkurve limitations, double the amount of quiet stars are included within the full dataset, this could cause an over-representation in the full test; however this would not affect the training results.

- Using 1 channel LS folding was detrimental to finding the true period of eclipsing binaries, only using a 1 channel approach led to significantly lowered accuracy of eclipsing binaries. Therefore a multiple channel approach was added as BLS was a better determinant of the optimal period.

- The categories in ranking of classification recall are - Quiet (0.932 recall), pulsator (0.884), and eclipsing binaries (0.863). In future revisions of this model, I would like to aim to increase the recall rate of eclipsing binaries as their recall lags significantly behind that of quiet stars.

## Limitations

- Brightness was not controlled for, in some models accuracy could be slightly overstated due to a reliance on brightness, but if so and to what extent was not fully confirmed.

- The quiet class is a catch-all class, it contains many other categories of stars, some of these classes could be similar to eclipsing binaries or pulsators. This could potentially lead to confusion within the model lowering accuracy for other star categories.

- Since we are using smaller quarters for the stars in the model, there could be some stars the model encounters which do not have enough data within the expected 90 day quarter, leading to inaccuracy in the model.

- As stated above, stars can have their periods hidden due to the preprocessing step leading to further inaccuracy further on in the model, this is another thing to reduce in future revisions of the model.

- Some mistakes were made with high levels of confidence, clearly indicating there is an underlying issue in the classfication of some star light curves, light curves with this issue are shown below:

![high confidence mistakes](images/model_mistakes_with_high_confidence.png)

## Setup and Usage

```
pip install -r requirements.txt
python build_dataset.py
python process_dataset.py
```
For users who want to use CUDA, make sure you download PyTorch's CUDA version at: https://pytorch.org/get-started/locally/

process_dataset.py downloads possibly thousands of stars and requires hours to complete, expect significant time investment for larger runs. Once the preprocessing is done, use your preferred choice of interfacing with python notebooks and run the notebook cells. Seeds are typically fixed, but can be changed by updating the variable within the python files.

## Repository Layout

```
build_dataset.py
process_dataset.py
train_model.ipynb
saved_models/...
data/...
requirements.txt
```

## Data and References

- Kirk, B. et al. 2016, Kepler Eclipsing Binary Stars. VII. The Catalog of Eclipsing Binaries Found in the Entire Kepler Data Set, AJ 151, 68

- Murphy, S. J. et al. 2019, Gaia-derived luminosities of Kepler A/F stars and the pulsator fraction across the δ Scuti instability strip, MNRAS 485, 2380

- Huber, D. et al. 2014, Revised Stellar Properties of Kepler Targets for the Quarter 1-16 Transit Detection Run, ApJS 211, 2

- Light curves from the Kepler mission via the Mikulski Archive for Space Telescopes (MAST); catalogs via VizieR (CDS, Strasbourg)

- Lightkurve Collaboration 2018, Lightkurve: Kepler and TESS time series analysis in Python
