# Temporal Calibration Notes
*For human use only*


## Todo

1. Store results and cache by testname so it is easy to compare?
2. 2. Make scripts easier to read and modify




## Notes

1. Ran default `download_panoptic.py` script for data



## Estimated Runtimes
| Script            | Run                                                     | Time               |
|-------------------|---------------------------------------------------------|--------------------|
| `check_data.py`   | cold (no `probes.json`)                                 | ~2 min             |
| `check_data.py`   | warm (probes cached)                                    | ~35 s              |
| `check_tracks.py` | cold (no track cache, full ~50 s window, `DOWNSCALE=2`) | ~5.5 min           |
| `check_tracks.py` | warm (all tracks cached)                                | ~20 s              |