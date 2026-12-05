# Setup and reproduction

1. Obtain authorized CASME II data and permission for cloud processing. The original manifest, private V2 run and feature bundle are not distributed here.
2. Kaggle/Colab Secrets: FMENET_DRIVE_TOKEN, FMENET_DRIVE_CLIENT_ID, FMENET_DRIVE_CLIENT_SECRET; optional GROQ_API_KEY. Never paste secrets into code or commit them.
3. Replace placeholder Drive folder/file IDs and owner email in the private notebook copy. Keep SHA-256 pins and privacy checks intact. Historical engines target the audited dataset release and feature fingerprints.
4. For frozen PAR select CPU/None, internet on, private notebook. Keep stage=train, resume=True, tag=PAR01, backbone_modes=['frozen'], epochs=50. For five seeds use [42,43,44,45,46] with all 14 default models.
5. Run the single cell; check completion marker and aggregate CSVs. stage=report reconstructs reports from compatible completed trials. checkpoint_every=0 commits each fold; positive interval saves epoch checkpoints. Existing trials are reused only if identity and integrity checks match.
6. Last-block/full GPU modes are unvalidated; check storage and licensing before enabling raw cloud processing.

Dependencies are listed in requirements.txt; versions are not pinned because the exact runtime environment must be taken from private trial metadata. Source sanitization changes only private identifiers and disables optional external review by default. Notebooks are regenerated with empty outputs. The archive is historical.
