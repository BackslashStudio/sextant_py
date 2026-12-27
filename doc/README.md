# sextant for Python: documentation

| Page | Contents |
|---|---|
| [install.md](install.md) | Installing from PyPI (`pip install pysextant`), from source or a wheel file, conda, what each platform needs at run time, troubleshooting |
| [api.md](api.md) | The core API (`import sextant`): figures, the 2D plot kinds (lines, scatter, bars, fills, stacks, arrow fields, reference lines), colormaps, scales, shared and twin axes, math in text, styling, layout, saving, the window, live updates, events, threads, errors |
| [3d.md](3d.md) | 3D scenes: `Axes3D`, the camera, `bar3d`, `surface`, `surface_tri`, `scatter3d`, `line3d`, `Plane2D`, translucency |
| [pyplot.md](pyplot.md) | `import sextant.pyplot as plt`: matplotlib-style code on sextant (deprecated) |
| [pyplot_migration.md](pyplot_migration.md) | How to replace each pyplot call with the core API |
| [reference.md](reference.md) | Every keyword option with its default, the enums, the data classes and the event fields |

The core API maps sextant's [C++ API](https://github.com/BackslashStudio/sextant) name for name; its
documentation describes the same behaviour in C++ terms.
