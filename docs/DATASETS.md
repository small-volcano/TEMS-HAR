# Data and experimental protocol

| Dataset | Provider | Window × axes | Stride | Train / validation / test | Epochs |
|---|---|---:|---:|---:|---:|
| WISDM | https://www.cis.fordham.edu/wisdm/dataset.php | 200 × 3 | 200 | 3451 / 739 / 740 | 200 |
| UCI-HAR condition | https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions | 128 × 9 | 32 | 14282 / 3061 / 3061 | 300 |
| USC-HAD | https://sipi.usc.edu/had/ | 256 × 6 | 128 | 14506 / 3109 / 3109 | 200 |
| PAMAP2 | https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring | 171 × 36 | 85 | 5220 / 1119 / 1119 | 200 |

WISDM preserves six activities and timestamp-contiguous segments. USC-HAD uses native six-axis readings and validates activity metadata before windowing. PAMAP2 uses 12 activities and 36 IMU channels, interpolates missing readings within contiguous activity segments, then downsamples by three. HAPT retains six basic activities and derives body acceleration, gyroscope, and total acceleration from continuously filtered records.

All partitions are random windows stratified by activity, split seed 20261003, nominal 70/15/15. The same indices are used for paired CNN/TEMS runs. Exact duplicate signals are removed before splitting. Standardization is fitted on training windows. Labels support offline activity-pure window construction. Participant-disjoint generalization is a different protocol.
