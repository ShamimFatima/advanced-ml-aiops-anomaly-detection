1. Long-window features dominate: roll_std_288 ranks first and roll_mean_288 ranks third, while short-window features have lower importance. This suggests that longer-term variability and operating-level changes are more influential than sudden short-lived spikes.

2. Dayofweek is the second most important feature, so calendar-related patterns materially influence predictions. This creates an operational risk of schedule-related bias and false alerts if normal weekly behaviour changes.

3. SHAP additivity error is 8.44e-15, showing that the feature contributions reconstruct the model output to numerical precision. This makes individual alert explanations traceable and useful for audit and operational review. The highest-scoring test point was a false alarm (true label 0).
