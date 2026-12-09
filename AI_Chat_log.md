# Prompts and responses

## Prompt 1

> how can i test output the few first rows to validate the data is correctly placed?

```python
def main():
    data = loader.load_data()
def load_data():
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    logs = []
    for track in tracks:
        data = pd.read_csv(os.path.join(datadir, track, 'driving_log.csv'), names=columns)
        data['center'] = data['center'].apply(path_leaf)
        data['left'] = data['left'].apply(path_leaf)
        data['right'] = data['right'].apply(path_leaf)
        data['track'] = track
        logs.append(data)
    return pd.concat(logs, ignore_index=True)
```

### Response

```python
def main():
    data = loader.load_data()

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)

    print(data.head())           # first 5 rows (data.head(10) for more)
    print(data.shape)            # (rows, columns)
    print(data.dtypes)           # steering/throttle/reverse/speed should be float64
    print(data['track'].value_counts())  # row count per track
```

**What to look for:**

- **`head()`**: `center`, `left` and `right` should be bare filenames like `center_2016_12_01_13_30_48_287.jpg`. `path_leaf` should have removed the folder part. `steering` should be a small number between -1 and 1.
- **`dtypes`**: If the number columns show `object` and not `float64`, your CSV probably has its own header row. Because you pass `names=columns`, pandas treats that header as a data row. To check, look for a row where `center == 'center'`. If you find one, add `skiprows=1` or use `header=0` in `read_csv`.
- **`value_counts()`**: Every track in `tracks` should appear with a sensible row count.

---

## Prompt 2

> with the braking changes, its not enough speed on the inclines sometimes

### Response

I changed how `drive.py` slows down for turns. Instead of cutting the throttle by the steering size, it now lowers the speed limit in turns:

```python
turn_speed_limit = SPEED_LIMIT / (1 + abs(steering_angle))
throttle = 1.0 - speed/turn_speed_limit
```

With your limit of 30, steering 0.5 gives a turn limit of 20 mph and full lock gives 15 mph. Below that limit the car always gets some throttle, and the slower it's going, the more it gets, so it can't stall on a hill. Above the limit it still brakes, as before.

With your `SPEED_LIMIT = 30`:

| Situation                     | Speed | Steering | Old throttle | New throttle        |
|-------------------------------|-------|----------|--------------|---------------------|
| Slow uphill bend              | 6     | 0.6      | 0.20         | 0.68                |
| Uphill bend, where it stalled | 12    | 0.6      | 0.00         | 0.36                |
| Fast into a sharp turn        | 25    | 0.6      | −0.43        | −0.33, still brakes |
| Straight                      | 25    | 0.0      | 0.17         | 0.17, unchanged     |

---

## Prompt 3

> the model does not pass the second track, it goes off the road on sharp bends

### Response

The numbers point to two problems that add up on track 2. The car goes into corners too fast, and the model doesn't steer hard enough when it gets there.

#### 1. The model under-steers in sharp turns

| Recorded steering  | Validation images | How hard v5 steers compared with you |
|--------------------|-------------------|--------------------------------------|
| Gentle (under 0.2) | 955               | 296%, so it over-steers              |
| Medium (0.2–0.5)   | 1,335             | 109%                                 |
| Sharp (above 0.5)  | 1,393             | 67%                                  |

Track 2 is where the sharp turns are. Its raw log has 1,881 frames with steering above 0.5, against 203 on track 1. In those turns v5 steers only two-thirds as much as you did, so it drifts wide on hairpins. It also over-steers when the road is nearly straight, which shows up as weaving.

Balancing isn't the cause: every sharp-turn frame from track 2 survived it. Models trained with MSE loss tend to predict values closer to the average than the real ones, and sharp turns are where that costs the most.

#### 2. The speed limit is back at 40

`drive.py` now has `SPEED_LIMIT = 40`, although the v4 commit had 20. The car's top speed is about 30, so at 40 it never brakes. It reaches the corners where it already under-steers at full speed, and each frame also waits about 66 ms for `model.predict`.

#### What I'd try, in this order

1. **Slow down for corners in `drive.py`.** This needs no retraining:

   ```python
   SPEED_LIMIT = 20
   ...
   steering_angle = float(model(image, training=False)[0][0])
   throttle = 1.0 - speed/SPEED_LIMIT - abs(steering_angle)
   ```

   On straights the car drives as before. In a sharp turn the throttle drops to zero or below, which brakes it. Calling `model(...)` directly also replies to the simulator faster than `model.predict`.

2. **Record recoveries where it fails.** Record a few short clips of steering back from the edge at the exact corner where v5 leaves the road, then retrain. The brief rewards targeted data over extra laps.

3. **Raise correction from 0.2 to 0.25 or 0.3.** The side-camera images would then teach stronger corrections back to the middle, which pushes the model towards steering harder. That makes it a good v6 row in the sheet.

Where does v5 leave the road on track 2, and at what speed limit did you test it? If it's always the same corner, step 2 is the most direct fix.
