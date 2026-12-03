# Temporal Calibration Notes
*For human use only*
**Not up to date**

## Todo

1. Store results and cache by testname so it is easy to compare?




## Notes

1. Ran default `download_panoptic.py` script for data
2. Scripts should be easy to add to and modify, there are lots of helper pieces under `scripts/helpers/`



## Estimated Runtimes
| Script            | Run                                                     | Time               |
|-------------------|---------------------------------------------------------|--------------------|
| `check_data.py`   | cold (no `probes.json`)                                 | ~2 min             |
| `check_data.py`   | warm (probes cached)                                    | ~35 s              |
| `check_tracks.py` | cold (no track cache, full ~50 s window, `DOWNSCALE=2`) | ~5.5 min           |
| `check_tracks.py` | warm (all tracks cached)                                | ~20 s              |