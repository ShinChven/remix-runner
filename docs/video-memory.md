# Memory for videos

The table was made for `minimax-h3-video@flash-int8`. The start and end frame version, `flash-frames-int8`,
has not been measured at each size. None of this page applies to `ltx-2.5-video`: mlx-serve does not check the memory
for its clips, and they have not been measured.

## What decides how long a video can be

The model works on every frame of a video at once, so they all have to fit in memory together. A larger picture or
a longer video needs more. Before each video, mlx-serve compares what the clip needs with the memory that is free,
and refuses a clip that does not fit. The number of steps makes no difference.

This is about what a 16:9 video needs, in GB. The columns are how long the finished video plays:

| Resolution | 1 s | 2 s | 3 s | 5 s | 8 s | 10 s | 15 s |
|---|---|---|---|---|---|---|---|
| 360p | 16 | 16 | 17 | 18 | 20 | 21 | 24 |
| 480p | 17 | 17 | 18 | 20 | 23 | 26 | 31 |
| 540p | 17 | 18 | 19 | 22 | 26 | 29 | 35 |
| 720p | 19 | 20 | 22 | 27 | 34 | 38 | - |
| 768p | 19 | 21 | 23 | 29 | 36 | 42 | - |
| 1080p | 24 | 28 | 31 | 43 | - | - | - |
| 1440p | 31 | 37 | - | - | - | - | - |

`-` is more than the 768 MB of uncompressed video that mlx-serve can return, whatever the memory. Reference images
add a little.

## How much is free

Free memory is what macOS and your open apps are not using. On a 64 GB Mac with a browser and Docker open, 29 GB
was free. mlx-serve looks again before every video, and lets the clip use all of it.

**There is no setting for this.** mlx-serve has an option called `--os-reserve-gib`, but it does not apply to
videos.

## Make room for a larger video

1. Quit apps that use a lot of memory, such as a browser with many tabs or Docker. Activity Monitor lists them
   under Memory.
2. Let other jobs finish first. An image job uses a lot of memory.
3. Restart the Mac if it has been on for a long time.

Then try again. The runner does not need a restart.

## When a video is refused

The job fails within seconds, with a message that names both numbers:

```
2560x1440 x 39 frames needs ~30.8 GB (...) but 29.0 GB is available: use a smaller canvas or fewer frames
```

Make room, or choose a shorter video or a lower resolution.
