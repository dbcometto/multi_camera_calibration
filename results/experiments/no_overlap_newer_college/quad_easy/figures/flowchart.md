```mermaid
flowchart TD
    A["🎥 Videos from the 4 rig cameras<br/>while the rig is carried around"] --> B["Fix lens bend<br/>using the known lens settings"]

    subgraph S1 ["Step 1: How is the rig moving? (front pair)"]
        B --> C["Front pair cam1 + cam0 is already calibrated<br/>and sees the same spots"]
        C --> D["Find the 3D position of shared spots<br/>(stereo triangulation)"]
        D --> E["Follow those spots to the next keyframe<br/>(PnP): rig motion in metres"]
    end

    subgraph S2 ["Step 2: How is each camera turning? (every camera alone)"]
        B --> F["Track spots on the still background<br/>in each camera's own video"]
        F --> G["Turning between nearby frames<br/>(5 point method + RANSAC)"]
        G --> H["Turning rate over time<br/>for every camera"]
    end

    subgraph S3 ["Step 3: Line up the clocks (background spline)"]
        H --> I["Fit a smooth curve (B-spline)<br/>to the front camera's turning rate"]
        I --> J["Slide the side camera's rates along it<br/>until they match"]
        J --> K["Result: time offset<br/>+ which way the side camera is turned"]
    end

    subgraph S4 ["Step 4: Place the side camera (hand-eye)"]
        E --> L["Rig motions A (metres)"]
        K --> M["Pick side camera frames<br/>at the corrected times"]
        M --> N["Side camera motions B<br/>(direction only, no distance)"]
        L --> O["Solve A X = X B<br/>rotation first, then position"]
        N --> O
    end

    O --> P["✅ Output: time offset, rotation and position<br/>of each side camera on the rig"]
    P --> Q["Compare with the dataset's Kalibr calibration<br/>and with timing left uncorrected"]
```
