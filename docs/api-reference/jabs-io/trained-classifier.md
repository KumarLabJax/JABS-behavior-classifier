# Trained Classifiers

Reading and writing the `.h5` files JABS saves trained classifiers in. To find out what a
classifier is without loading its model, use `read_classifier_info`:

```python
from pathlib import Path

from jabs.io.trained_classifier import read_classifier_info

info = read_classifier_info(Path("Grooming.h5"))
info.classifier_type  # "XGBoost"
info.feature_version  # 21
info.window_size  # 60
info.behavior_names  # ["Grooming"]
info.settings  # {"cm_units": True, "social": False, ...}
```

`jabs-cli classifier-info` prints the same information as JSON.

::: jabs.io.trained_classifier.read_classifier_info
    options:
      show_root_heading: true

::: jabs.io.trained_classifier.TrainedClassifierInfo
    options:
      show_root_heading: true
