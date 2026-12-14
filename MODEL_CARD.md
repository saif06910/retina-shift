# Retina Shift model card

**Research and portfolio project only. Not a medical device and not for clinical use.**

The model accepts a 64 × 64 RGB fundus image and estimates whether the source benchmark label is moderate diabetic retinopathy or higher. It is a small convolutional classifier initialized from scratch. Validation-derived temperature scaling changes the confidence estimates, and a separate confidence threshold defines deferral. The threshold was selected before test evaluation.

Training, validation and test images follow the released RetinaMNIST splits. The stress test makes correlated, altered copies of the same held-out images. Blur and reduced brightness simulate specific image changes. They do not represent new patients, cameras, hospitals, or grades assigned after actual acquisition errors. The supplied arrays have no patient IDs for auditing cross-split leakage or repeated eyes. The test reports per-condition ranking, squared probability error, and selective coverage and error. See [the captured results](results/metrics.csv).

The probability concerns the benchmark label under the tested protocol. Transportability, demographic performance and clinical utility were not evaluated. The saved artifacts are TorchScript and JSON, with a recorded SHA-256 checksum, seed, training length, and calibration settings. Create them locally from the official dataset. See [attribution](ATTRIBUTION.md) for source and license information.
